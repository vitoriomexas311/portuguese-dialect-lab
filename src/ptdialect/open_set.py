"""Preregistered cached-only leave-one-regional-label-out confidence diagnostic."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score

from .benchmark import balanced_subset, benchmark_identity, validate_isolation
from .io import digest, read_jsonl, revision, utcnow, write_json
from .metrics import speaker_weights
from .runner import inference_records, labeled_pool_split

EXPECTED = {
    "benchmark_identity": "70f80f1e17e5e25b31f23c13de17b8663cb1e7d1b0c30e112730767e551f9a57",
    "training_digest": "ed67d8b6c5d9f5c112c98cd1f43ddc133476a13131e88782e15014f04bc79655",
    "evaluation_digest": "72556a174eafc14759a24edf417a24465f55d1a3d52b2e46fedf8dfd2e97be1e",
}
PINS = {
    "facebook/wav2vec2-xls-r-300m": "1a640f32ac3e39899438a2931f9924c02f080a54",
    "microsoft/wavlm-base-plus": "4c66d4806a428f2e922ccfa1a962776e232d487b",
    "openai/whisper-small": "973afd24965f72e36ca33b3055d56a652f456b4d",
}
METRICS = ("novelty_auroc", "unknown_false_accept_rate", "known_coverage",
           "known_closed_accuracy", "known_accuracy_rejections_wrong", "known_accepted_only_accuracy")


def known_coverage_threshold(known_confidence, known_weights, target=.9):
    """Largest observed threshold with >= target known weight accepted, ties in."""
    p, w = np.asarray(known_confidence, float), np.asarray(known_weights, float)
    if (p.ndim != 1 or p.shape != w.shape or not len(p) or not np.isfinite(p).all()
            or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0
            or (p < 0).any() or (p > 1).any() or not 0 < target <= 1):
        raise ValueError("Finite nonempty known confidences/positive weight required")
    order = np.argsort(-p, kind="stable")
    boundary = np.searchsorted(np.cumsum(w[order]), target * w.sum(), side="left")
    return float(p[order[min(boundary, len(p) - 1)]])


def open_set_metrics(truth, probabilities, weights, known_labels, threshold):
    """Unknown references stay outside known class indices; unknown is positive."""
    truth, p, w = np.asarray(truth), np.asarray(probabilities, float), np.asarray(weights, float)
    if (p.shape != (len(truth), len(known_labels)) or w.shape != (len(truth),)
            or len(set(known_labels)) != len(known_labels) or len(known_labels) < 2
            or not np.isfinite(p).all() or (p < 0).any()
            or not np.allclose(p.sum(axis=1), 1, atol=1e-5)
            or not np.isfinite(w).all() or (w < 0).any()
            or not np.isfinite(threshold) or not 0 <= threshold <= 1):
        raise ValueError("Invalid open-set probability/weight/label policy")
    known = np.isin(truth, known_labels)
    if w[known].sum() <= 0 or w[~known].sum() <= 0:
        raise ValueError("Both known and unknown evaluation weight are required")
    confidence, prediction = p.max(axis=1), np.asarray(known_labels)[p.argmax(axis=1)]
    accepted = confidence >= threshold
    correct = prediction == truth
    kw, uw = w[known].sum(), w[~known].sum()
    aw = w[known & accepted].sum()
    return {
        "novelty_auroc": float(roc_auc_score(~known, 1 - confidence, sample_weight=w)),
        "unknown_false_accept_rate": float(w[~known & accepted].sum() / uw),
        "known_coverage": float(aw / kw),
        "known_closed_accuracy": float(w[known & correct].sum() / kw),
        "known_accuracy_rejections_wrong": float(w[known & correct & accepted].sum() / kw),
        "known_accepted_only_accuracy": float(w[known & correct & accepted].sum() / aw) if aw else None,
    }


def bootstrap_metrics(truth, probabilities, speakers, known_labels, threshold, resamples=1000, seed=42):
    """Resample entire speaker proxies within each original reference class."""
    truth, speakers = np.asarray(truth), np.asarray(speakers)
    if resamples < 1 or truth.shape != speakers.shape:
        raise ValueError("Positive resample count and matching references/groups required")
    strata = {}
    for group in sorted(set(speakers)):
        refs = set(truth[speakers == group])
        if len(refs) != 1:
            raise ValueError("Each development group must have one reference class")
        strata.setdefault(next(iter(refs)), []).append(group)
    base = speaker_weights(speakers)
    rng = np.random.default_rng(seed)
    values = {metric: [] for metric in METRICS}
    for _ in range(resamples):
        multiplicity = Counter()
        for label in sorted(strata):
            groups = strata[label]
            multiplicity.update(rng.choice(groups, len(groups), replace=True))
        weights = base * np.asarray([multiplicity[g] for g in speakers])
        scores = open_set_metrics(truth, probabilities, weights, known_labels, threshold)
        for metric, score in scores.items():
            if score is not None:
                values[metric].append(score)
    return {
        "resamples": resamples, "seed": seed, "unit": "contributor_group",
        "stratified_by_original_reference_class": True, "threshold_refitted": False,
        "heads_refitted": False, "repeated_cluster_multiplicity_counted": True,
        "interpretation": "Conditional development-group resampling; only 2/3 unknown groups; no population or training uncertainty guarantee",
        "intervals": {k: {"low": float(np.quantile(v, .025)), "high": float(np.quantile(v, .975)),
                           "valid_draws": len(v)} if v else {"low": None, "high": None, "valid_draws": 0}
                      for k, v in values.items()},
    }


def prepare_cohort(manifest):
    records = read_jsonl(manifest)
    validate_isolation(records)
    train = balanced_subset([r for r in records if r["split"] == "train"], 150, seed=42)
    evaluation = balanced_subset([r for r in records if r["split"] == "dev"], 50, seed=42)
    labeled, pool = labeled_pool_split(train, .8, 42)
    observed = {"benchmark_identity": benchmark_identity(records),
                "training_digest": digest([r["id"] for r in labeled]),
                "evaluation_digest": digest([r["id"] for r in evaluation])}
    if observed != EXPECTED or (len(labeled), len(evaluation), len(pool)) != (327, 142, 89):
        raise ValueError("Frozen regional diagnostic cohort differs from preregistration")
    labels = sorted({r["label"] for r in labeled})
    if len(labels) != 5 or set(labels) != {r["label"] for r in evaluation}:
        raise ValueError("Exactly five matching regional labels required")
    return labeled, evaluation, labels


def _cached_matrix(records):
    from . import features
    old_pins, old_seconds = dict(features.MODEL_REVISIONS), features.MAX_SECONDS
    def deny(*args, **kwargs):
        raise RuntimeError("open-set strict cache-only guard: encoder/audio call forbidden")
    try:
        features.MODEL_REVISIONS.update(PINS)
        features.MAX_SECONDS = 10
        if features.MODELS["whisper"] != "openai/whisper-small":
            raise ValueError("Preregistered diagnostic requires unchanged Whisper-small")
        identities = [features._identity(name) for name in ("xlsr", "wavlm", "whisper")]
        if any(i["implementation_sha256"] != "15b0d3e909af135d144960b0c6c468312785bd758d28846baae04fae2d1ec9ae" for i in identities):
            raise ValueError("Frozen feature implementation differs from preregistration")
        with patch.object(features, "_FrozenEncoder", side_effect=deny), patch.object(features, "_audio", side_effect=deny):
            matrix, ids = features.build_features(inference_records(records), "multi_encoder", Path(".artifacts/features"))
        if ids != [r["id"] for r in records]:
            raise ValueError("Feature rows do not align with input IDs")
        if matrix.shape != (len(records), 5120):
            raise ValueError("Frozen fusion block widths changed")
        return matrix, identities
    finally:
        features.MODEL_REVISIONS.clear(); features.MODEL_REVISIONS.update(old_pins)
        features.MAX_SECONDS = old_seconds


def run(manifest=".artifacts/data/benchmark-regional.jsonl", output="results/open-set"):
    from .methods import make_estimator
    start = time.monotonic()
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    report = {"schema": "regional-label-holdout-confidence-v1", "code_commit": revision(), "started_at": utcnow(),
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "protocol_sha256": hashlib.sha256(Path("docs/methods/open-set-protocol.md").read_bytes()).hexdigest(),
              "status": "running", "diagnostic_only": True, "not_a_new_primary_method": True,
              "recipe": {"methods": ["D11", "D27"], "seed": 42, "duration": 10, "C": 1,
                         "train_cap": 150, "dev_cap": 50, "labeled_fraction": .8, "bootstrap": 1000,
                         "known_coverage_target": .9, "unknown_positive_score": "1-max_probability",
                         "threshold_selection": "known development only, reused for diagnostic scoring"},
              "cohort": EXPECTED, "test_audio_accessed": False,
              "cache_guards": ["_FrozenEncoder construction blocked", "_audio waveform decoding blocked"],
              "fits": []}
    write_json(output / "audit.json", report)
    try:
        train, evaluation, labels = prepare_cohort(manifest)
        X, identities = _cached_matrix(train + evaluation)
        report["feature_identities"] = identities
        report["support"] = {"labeled_train_clips": len(train), "training_groups": len({r['speaker_id'] for r in train}),
                             "dev_clips": len(evaluation), "dev_groups": len({r['speaker_id'] for r in evaluation}),
                             "unlabeled_pool_used": False}
        truth = np.asarray([r["label"] for r in evaluation])
        speakers = np.asarray([r["speaker_id"] for r in evaluation])
        weights = speaker_weights(speakers)
        aliases = {group: f"group-{i:02d}" for i, group in enumerate(sorted(set(speakers)))}
        predictions = []
        for withheld in labels:
            known_labels = [label for label in labels if label != withheld]
            keep = np.asarray([r["label"] != withheld for r in train])
            fitted_records = [r for r, selected in zip(train, keep) if selected]
            y = np.asarray([known_labels.index(r["label"]) for r in fitted_records])
            if set(y) != set(range(4)):
                raise ValueError("Every one of four fitted classes must occur")
            known = truth != withheld
            for method in ("D11", "D27"):
                features = X if method == "D27" else X[:, -1536:]
                estimator = make_estimator(method, 4, 42)
                t = time.monotonic(); estimator.fit(features[:len(train)][keep], y)
                fit_seconds = time.monotonic() - t
                p = estimator.predict_proba(features[len(train):])
                if not np.array_equal(estimator.classes_, np.arange(4)):
                    raise ValueError("Fitted class columns are not fixed integer order")
                threshold = known_coverage_threshold(p[known].max(axis=1), weights[known])
                scores = open_set_metrics(truth, p, weights, known_labels, threshold)
                bootstrap = bootstrap_metrics(truth, p, speakers, known_labels, threshold)
                row = {"method": method, "withheld": withheld, "known_class_order": known_labels,
                       "remaining_train_clips": len(y), "remaining_train_groups": len({r['speaker_id'] for r in fitted_records}),
                       "remaining_training_digest": digest([r['id'] for r in fitted_records]),
                       "unknown_train_rows_removed": int((~keep).sum()),
                       "unknown_dev_clips": int((~known).sum()), "unknown_dev_groups": len(set(speakers[~known])),
                       "known_dev_clips": int(known.sum()), "known_dev_groups": len(set(speakers[known])),
                       "threshold": threshold, "fit_seconds": fit_seconds, "metrics": scores, "bootstrap": bootstrap}
                report["fits"].append(row)
                for i, probability in enumerate(p):
                    predictions.append({"method": method, "withheld": withheld, "clip_alias": f"row-{i:03d}",
                                        "group_alias": aliases[speakers[i]], "original_reference_class": str(truth[i]),
                                        "unknown": bool(not known[i]), "predicted_known_label": known_labels[int(probability.argmax())],
                                        "confidence": float(probability.max()), "accepted": bool(probability.max() >= threshold),
                                        **{f"p_{j}": float(value) for j, value in enumerate(probability)}})
                write_json(output / "audit.json", report)
        for name, rows in (("anonymous-predictions.csv", predictions), ("summary.csv", [
                {**{k: row[k] for k in ("method", "withheld", "unknown_dev_clips", "unknown_dev_groups", "threshold")}, **row["metrics"]}
                for row in report["fits"]])):
            with (output / name).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader(); writer.writerows(rows)
        report.update(status="completed", finished_at=utcnow(), wall_seconds=time.monotonic() - start)
        write_json(output / "audit.json", report)
        render(report, output)
        return report
    except Exception as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc), finished_at=utcnow(), wall_seconds=time.monotonic() - start)
        write_json(output / "audit.json", report)
        raise


def render(report, output):
    """Readable standalone plots from aggregate scores only; no speech I/O."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    names = {"pt-BR-interior_sp": "Interior SP", "pt-BR-minas_gerais": "Mineiro",
             "pt-BR-nordeste": "Nordestino", "pt-BR-rio_janeiro": "Carioca", "pt-BR-sao_paulo": "Paulistano"}
    labels = sorted({r["withheld"] for r in report["fits"]})
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.7), sharey=True)
    for axis, metric, title in zip(axes, ("novelty_auroc", "unknown_false_accept_rate", "known_accuracy_rejections_wrong"),
                                    ("Novelty AUROC\nUnknown positive; chance = 0.5", "Unknown false-accept rate\nLower is better", "Known accuracy\nRejections count as wrong")):
        for method, offset, color, marker in (("D11", -.12, "#2166AC", "o"), ("D27", .12, "#B35806", "s")):
            rows = [next(r for r in report["fits"] if r["method"] == method and r["withheld"] == label) for label in labels]
            means = np.array([r["metrics"][metric] for r in rows])
            low = np.array([r["bootstrap"]["intervals"][metric]["low"] for r in rows])
            high = np.array([r["bootstrap"]["intervals"][metric]["high"] for r in rows])
            y = np.arange(len(labels)) + offset
            axis.hlines(y, low, high, color=color, lw=2, alpha=.75)
            axis.plot(means, y, marker, color=color, markersize=7, label=method)
        axis.set(title=title, xlim=(-.025, 1.025))
        axis.xaxis.set_major_formatter(PercentFormatter(1)); axis.grid(axis="x", alpha=.25)
        axis.set_axisbelow(True)
        if metric == "novelty_auroc": axis.axvline(.5, color="#555555", ls="--", lw=1)
    supports = {label: next(r["unknown_dev_groups"] for r in report["fits"] if r["withheld"] == label) for label in labels}
    axes[0].set_yticks(range(len(labels)), [f"{names[label]}  (n={supports[label]})" for label in labels]); axes[0].invert_yaxis()
    axes[0].set_ylabel("Withheld regional label (unknown contributor groups)")
    handles, legend_labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper right", bbox_to_anchor=(.98, .94),
               ncol=2, title="Frozen head recipe", frameon=False)
    fig.suptitle("Withholding a regional label: does confidence recognize the unknown?", fontsize=16, weight="bold", y=.98)
    fig.text(.5, .025, "Five-region development diagnostic • 142 clips / 13 contributor groups • 95% stratified group-bootstrap intervals (1,000 draws)\nThreshold uses known development only at ≥90% empirical known coverage; same known examples reused. Not worldwide OOD evidence.", ha="center", va="bottom", fontsize=10)
    fig.tight_layout(rect=(0, .13, 1, .91))
    for ext in ("png", "svg"):
        target = Path(output) / f"regional-label-holdout.{ext}"
        fig.savefig(target, dpi=180, bbox_inches="tight")
        if ext == "svg":
            target.write_text("\n".join(line.rstrip() for line in target.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=".artifacts/data/benchmark-regional.jsonl")
    parser.add_argument("--output", default="results/open-set")
    args = parser.parse_args()
    print(json.dumps({k: v for k, v in run(args.manifest, args.output).items() if k in {"status", "code_commit", "wall_seconds"}}))
