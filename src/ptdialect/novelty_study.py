"""Train-distance selectors on the preregistered cached regional holdout folds."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .io import digest, revision, utcnow, write_json
from .metrics import speaker_weights
from .open_set import EXPECTED, METRICS, _cached_matrix, prepare_cohort

BASELINE_HASHES = {
    "audit.json": "047b761209b1d14f08d957d12d796b34db027c00f6ac2c5a1ed6d139b6cabd02",
    "anonymous-predictions.csv": "189ffd2a99a72b58952ea3ba7ed35126fbd2def3a5c397385af3337b3a6a79b4",
}
SELECTORS = ("max_probability", "within_class_mahalanobis", "cosine_neighbors")


class TrainDistances:
    """One known-train-only projection shared by two fixed novelty scores."""
    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        if (X.ndim != 2 or y.shape != (len(X),) or len(X) < 3 or X.shape[1] < 1
                or not np.isfinite(X).all() or len(set(y)) < 2):
            raise ValueError("Finite matching known training features/classes required")
        self.classes_ = np.unique(y)
        self.scaler_ = StandardScaler().fit(X)
        if not np.any(self.scaler_.var_ > 1e-12):
            raise ValueError("Degenerate training variance")
        dimension = min(32, len(X) - 1, X.shape[1])
        self.pca_ = PCA(n_components=dimension, svd_solver="randomized", random_state=42,
                        iterated_power=7, n_oversamples=10, power_iteration_normalizer="QR", whiten=False)
        # Transform with fitted components for identical train/query coordinates.
        self.pca_.fit(self.scaler_.transform(X))
        Z = self.pca_.transform(self.scaler_.transform(X))
        self.centroids_ = np.asarray([Z[y == label].mean(axis=0) for label in self.classes_])
        residual = Z - np.asarray([self.centroids_[np.flatnonzero(self.classes_ == label)[0]] for label in y])
        self.covariance_ = LedoitWolf(assume_centered=True).fit(residual)
        eigenvalues = np.linalg.eigvalsh(self.covariance_.covariance_)
        if not np.isfinite(eigenvalues).all() or eigenvalues.max() <= 1e-12 or eigenvalues.min() < -1e-10:
            raise ValueError("Degenerate/nonfinite within-class covariance")
        self.normalized_train_ = self._unit(Z)
        self.k_ = min(5, len(X))
        self.audit_ = {"training_rows": len(X), "input_width": X.shape[1], "projection_dimension": dimension,
                       "scaler": "unweighted training StandardScaler", "pca_solver": "randomized",
                       "pca_seed": 42, "pca_iterated_power": 7, "pca_oversamples": 10,
                       "pca_power_normalizer": "QR", "pca_whiten": False,
                       "explained_variance_ratio_sum": float(self.pca_.explained_variance_ratio_.sum()),
                       "covariance": "LedoitWolf pooled within-class train residuals; assume_centered=True",
                       "covariance_shrinkage": float(self.covariance_.shrinkage_),
                       "covariance_min_eigenvalue": float(eigenvalues.min()),
                       "covariance_max_eigenvalue": float(eigenvalues.max()),
                       "covariance_rank": int(np.linalg.matrix_rank(self.covariance_.covariance_)),
                       "nearest_train_vectors": self.k_}
        return self

    @staticmethod
    def _unit(Z):
        norm = np.linalg.norm(Z, axis=1)
        if not np.isfinite(norm).all() or (norm <= 1e-12).any():
            raise ValueError("Undefined zero/nonfinite L2-normalized projection")
        return Z / norm[:, None]

    def score(self, X):
        X = np.asarray(X, float)
        if X.ndim != 2 or X.shape[1] != self.scaler_.n_features_in_ or not np.isfinite(X).all():
            raise ValueError("Finite matching query feature width required")
        Z = self.pca_.transform(self.scaler_.transform(X))
        delta = Z[:, None, :] - self.centroids_[None, :, :]
        distance = np.einsum("nkd,df,nkf->nk", delta, self.covariance_.precision_, delta, optimize=True)
        if not np.isfinite(distance).all() or (distance < -1e-8).any():
            raise ValueError("Invalid squared Mahalanobis distances")
        cosine = np.clip(1 - self._unit(Z) @ self.normalized_train_.T, 0, 2)
        return {"within_class_mahalanobis": np.maximum(distance.min(axis=1), 0),
                "cosine_neighbors": np.partition(cosine, self.k_ - 1, axis=1)[:, :self.k_].mean(axis=1)}


def novelty_threshold(known_scores, known_weights, target=.9):
    scores, weights = np.asarray(known_scores, float), np.asarray(known_weights, float)
    if (scores.ndim != 1 or scores.shape != weights.shape or not len(scores)
            or not np.isfinite(scores).all() or not np.isfinite(weights).all()
            or (weights < 0).any() or weights.sum() <= 0 or not 0 < target <= 1):
        raise ValueError("Finite nonempty known novelty/positive weights required")
    order = np.argsort(scores, kind="stable")
    boundary = np.searchsorted(np.cumsum(weights[order]), target * weights.sum(), side="left")
    return float(scores[order[min(boundary, len(scores) - 1)]])


def selector_metrics(truth, p, weights, known_labels, scores, threshold):
    truth, p, w, scores = np.asarray(truth), np.asarray(p, float), np.asarray(weights, float), np.asarray(scores, float)
    if (p.shape != (len(truth), len(known_labels)) or w.shape != truth.shape or scores.shape != truth.shape
            or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-5)
            or not np.isfinite(scores).all() or not np.isfinite(w).all() or (w < 0).any() or not np.isfinite(threshold)):
        raise ValueError("Invalid score/probability/weight rows")
    known = np.isin(truth, known_labels)
    kw, uw = w[known].sum(), w[~known].sum()
    if kw <= 0 or uw <= 0:
        raise ValueError("Both known/unknown evaluation weight required")
    accepted = scores <= threshold
    correct = np.asarray(known_labels)[p.argmax(axis=1)] == truth
    aw = w[known & accepted].sum()
    return {"novelty_auroc": float(roc_auc_score(~known, scores, sample_weight=w)),
            "unknown_false_accept_rate": float(w[~known & accepted].sum() / uw),
            "known_coverage": float(aw / kw),
            "known_closed_accuracy": float(w[known & correct].sum() / kw),
            "known_accuracy_rejections_wrong": float(w[known & correct & accepted].sum() / kw),
            "known_accepted_only_accuracy": float(w[known & correct & accepted].sum() / aw) if aw else None}


def paired_bootstrap(truth, p, speakers, known_labels, scores, thresholds, resamples=1000):
    truth, speakers = np.asarray(truth), np.asarray(speakers)
    if resamples < 1 or truth.shape != speakers.shape:
        raise ValueError("Positive resamples and matching reference/group rows required")
    strata = {}
    for group in sorted(set(speakers)):
        refs = set(truth[speakers == group])
        if len(refs) != 1:
            raise ValueError("Each development group must have one original reference class")
        strata.setdefault(next(iter(refs)), []).append(group)
    rng = np.random.default_rng(42)
    base = speaker_weights(speakers)
    draws = {name: {metric: [] for metric in METRICS} for name in SELECTORS}
    paired = {name: {metric: [] for metric in METRICS} for name in SELECTORS[1:]}
    for _ in range(resamples):
        copies = Counter()
        for label in sorted(strata):
            groups = strata[label]; copies.update(rng.choice(groups, len(groups), replace=True))
        weight = base * np.asarray([copies[g] for g in speakers])
        current = {name: selector_metrics(truth, p, weight, known_labels, scores[name], thresholds[name]) for name in SELECTORS}
        for name in SELECTORS:
            for metric in METRICS:
                value = current[name][metric]
                if value is not None:
                    draws[name][metric].append(value)
                    if name != SELECTORS[0] and current[SELECTORS[0]][metric] is not None:
                        paired[name][metric].append(value - current[SELECTORS[0]][metric])
    def intervals(values):
        return {metric: {"low": float(np.quantile(v, .025)), "high": float(np.quantile(v, .975)), "valid_draws": len(v)}
                if v else {"low": None, "high": None, "valid_draws": 0} for metric, v in values.items()}
    return {"resamples": resamples, "seed": 42, "unit": "contributor_group",
            "stratified_by_original_reference_class": True, "shared_draws_for_all_selectors": True,
            "transforms_heads_thresholds_refitted": False, "paired_difference": "new_minus_max_probability",
            "intervals": {name: intervals(values) for name, values in draws.items()},
            "paired_intervals": {name: intervals(values) for name, values in paired.items()}}


def frozen_baseline(root, evaluation):
    root = Path(root)
    for name, expected in BASELINE_HASHES.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Frozen confidence baseline evidence changed")
    report = json.loads((root / "audit.json").read_text())
    if report["cohort"] != EXPECTED or report["status"] != "completed":
        raise ValueError("Baseline cohort/status mismatch")
    rows = list(csv.DictReader((root / "anonymous-predictions.csv").open()))
    speakers = [r["speaker_id"] for r in evaluation]
    aliases = {g: f"group-{i:02d}" for i, g in enumerate(sorted(set(speakers)))}
    output = {}
    for fit in report["fits"]:
        selected = [r for r in rows if (r["method"], r["withheld"]) == (fit["method"], fit["withheld"])]
        if len(selected) != len(evaluation): raise ValueError("Baseline prediction count differs")
        for i, (row, record) in enumerate(zip(selected, evaluation)):
            if (row["clip_alias"] != f"row-{i:03d}" or row["group_alias"] != aliases[record["speaker_id"]]
                    or row["original_reference_class"] != record["label"]):
                raise ValueError("Baseline anonymous rows differ from original cohort ordering")
        output[fit["method"], fit["withheld"]] = (fit, np.asarray([[float(row[f"p_{j}"]) for j in range(4)] for row in selected]))
    return report, output


def run(manifest=".artifacts/data/benchmark-regional.jsonl", output="results/distance-novelty", baseline="results/open-set"):
    start = time.monotonic(); output = Path(output); output.mkdir(parents=True, exist_ok=True)
    report = {"schema": "regional-train-distance-novelty-v1", "status": "running", "code_commit": revision(), "started_at": utcnow(),
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "protocol_sha256": hashlib.sha256(Path("docs/methods/distance-novelty-protocol.md").read_bytes()).hexdigest(),
              "baseline_files_sha256": BASELINE_HASHES, "diagnostic_only": True, "new_primary_detector_ids": 0,
              "test_audio_accessed": False, "cohort": EXPECTED, "fits": []}
    write_json(output / "audit.json", report)
    try:
        train, evaluation, labels = prepare_cohort(manifest)
        base_report, base = frozen_baseline(baseline, evaluation)
        matrix, identities = _cached_matrix(train + evaluation)
        if identities != base_report["feature_identities"]: raise ValueError("Baseline feature identity mismatch")
        report["feature_identities"] = identities
        report["cache_guards"] = ["_FrozenEncoder construction blocked", "_audio waveform loading blocked"]
        report["recipe"] = {"selectors": SELECTORS, "seed": 42, "duration": 10, "pca_components": 32,
                            "neighbors": 5, "known_coverage_target": .9, "bootstrap": 1000,
                            "probabilities": "exact frozen original confidence-study CSV; heads not refitted",
                            "unlabeled_pool_used": False, "all_new_transforms_fit": "known training rows only"}
        truth = np.asarray([r["label"] for r in evaluation]); speakers = np.asarray([r["speaker_id"] for r in evaluation])
        weights = speaker_weights(speakers)
        aliases = {g: f"group-{i:02d}" for i, g in enumerate(sorted(set(speakers)))}
        anonymous = []
        for withheld in labels:
            keep = np.asarray([r["label"] != withheld for r in train]); known = truth != withheld
            remaining = [r for r, selected in zip(train, keep) if selected]
            known_labels = [label for label in labels if label != withheld]
            y = np.asarray([known_labels.index(r["label"]) for r in remaining])
            for method in ("D11", "D27"):
                original, p = base[method, withheld]
                if original["remaining_training_digest"] != digest([r["id"] for r in remaining]) or original["known_class_order"] != known_labels:
                    raise ValueError("Baseline remaining training digest/classes differ")
                X = matrix if method == "D27" else matrix[:, -1536:]
                t = time.monotonic(); distances = TrainDistances().fit(X[:len(train)][keep], y)
                scores = {"max_probability": 1-p.max(axis=1), **distances.score(X[len(train):])}
                transform_seconds = time.monotonic() - t
                thresholds = {name: novelty_threshold(values[known], weights[known]) for name, values in scores.items()}
                measured = {name: selector_metrics(truth, p, weights, known_labels, values, thresholds[name]) for name, values in scores.items()}
                if not all(abs(measured["max_probability"][key] - original["metrics"][key]) < 1e-12 for key in METRICS):
                    raise ValueError("Replayed confidence metrics differ from frozen baseline")
                bootstrap = paired_bootstrap(truth, p, speakers, known_labels, scores, thresholds)
                for metric in METRICS:
                    for bound in ("low", "high"):
                        if abs(bootstrap["intervals"]["max_probability"][metric][bound] - original["bootstrap"]["intervals"][metric][bound]) > 1e-12:
                            raise ValueError("Paired bootstrap does not reproduce original confidence intervals")
                row = {key: original[key] for key in ("method", "withheld", "known_class_order", "remaining_train_clips", "remaining_train_groups", "remaining_training_digest", "unknown_train_rows_removed", "unknown_dev_clips", "unknown_dev_groups", "known_dev_clips", "known_dev_groups")}
                row.update(projection_audit=distances.audit_, transform_seconds=transform_seconds,
                           thresholds=thresholds, metrics=measured, bootstrap=bootstrap,
                           baseline_metrics_and_intervals_reproduced=True)
                report["fits"].append(row)
                for name, values in scores.items():
                    for i, value in enumerate(values):
                        anonymous.append({"method": method, "withheld": withheld, "selector": name, "clip_alias": f"row-{i:03d}",
                                          "group_alias": aliases[speakers[i]], "original_reference_class": str(truth[i]),
                                          "unknown": bool(not known[i]), "novelty_score": float(value),
                                          "accepted": bool(value <= thresholds[name]), "fixed_predicted_label": known_labels[int(p[i].argmax())]})
                write_json(output / "audit.json", report)
        summary = []
        for fit in report["fits"]:
            for name in SELECTORS:
                summary.append({"method": fit["method"], "withheld": fit["withheld"], "selector": name,
                                "unknown_groups": fit["unknown_dev_groups"], "threshold": fit["thresholds"][name], **fit["metrics"][name]})
        for filename, rows in (("summary.csv", summary), ("anonymous-scores.csv", anonymous)):
            with (output / filename).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n"); writer.writeheader(); writer.writerows(rows)
        report.update(status="completed", finished_at=utcnow(), wall_seconds=time.monotonic() - start)
        write_json(output / "audit.json", report); render(report, output)
        return report
    except Exception as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc), finished_at=utcnow(), wall_seconds=time.monotonic() - start)
        write_json(output / "audit.json", report); raise


def render(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    names = {"pt-BR-interior_sp": "Interior SP", "pt-BR-minas_gerais": "Mineiro", "pt-BR-nordeste": "Nordestino", "pt-BR-rio_janeiro": "Carioca", "pt-BR-sao_paulo": "Paulistano"}
    labels = sorted(names)
    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey=True)
    for row, method in enumerate(("D11", "D27")):
        for axis, metric, title in zip(axes[row], ("novelty_auroc", "unknown_false_accept_rate"), ("Unknown-positive novelty AUROC", "Unknown false-accept rate (lower better)")):
            for selector, offset, color, marker, legend in (("max_probability", -.18, "#666666", "o", "Max probability"), ("within_class_mahalanobis", 0, "#2166AC", "s", "Within-class Mahalanobis"), ("cosine_neighbors", .18, "#B35806", "^", "5 cosine neighbors")):
                fits = [next(f for f in report["fits"] if f["method"] == method and f["withheld"] == label) for label in labels]
                values = [f["metrics"][selector][metric] for f in fits]
                lo = [f["bootstrap"]["intervals"][selector][metric]["low"] for f in fits]
                hi = [f["bootstrap"]["intervals"][selector][metric]["high"] for f in fits]
                y = np.arange(5) + offset
                axis.hlines(y, lo, hi, color=color, alpha=.7); axis.plot(values, y, marker, color=color, label=legend)
            axis.set(xlim=(-.025, 1.025), title=f"{method}: {title}"); axis.xaxis.set_major_formatter(PercentFormatter(1)); axis.grid(axis="x", alpha=.2)
            if metric == "novelty_auroc": axis.axvline(.5, color="#555555", ls="--", lw=1)
        axes[row, 0].set_yticks(range(5), [f"{names[label]} (n={next(f['unknown_dev_groups'] for f in report['fits'] if f['withheld']==label)})" for label in labels])
    axes[0,0].invert_yaxis()
    handles, legends = axes[0,0].get_legend_handles_labels(); fig.legend(handles, legends, loc="upper center", bbox_to_anchor=(.55,.95), ncol=3, frameon=False)
    fig.suptitle("Can training-feature distances improve unseen-label rejection?", fontsize=16, weight="bold", y=.99)
    fig.text(.5,.025,"Five-region development diagnostic • same fixed head predictions • 95% stratified group-bootstrap intervals (1,000 paired draws)\nEach selector threshold uses known development only at ≥90% empirical coverage; known examples reused. Unknown n=2/3 groups, not worldwide OOD evidence.",ha="center",va="bottom",fontsize=9.5)
    fig.tight_layout(rect=(0,.10,1,.91))
    for ext in ("png","svg"):
        path=Path(output)/f"train-distance-novelty.{ext}";fig.savefig(path,dpi=180,bbox_inches="tight")
        if ext=="svg":path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines())+"\n")
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--manifest",default=".artifacts/data/benchmark-regional.jsonl");parser.add_argument("--output",default="results/distance-novelty");parser.add_argument("--baseline",default="results/open-set");args=parser.parse_args()
    result=run(args.manifest,args.output,args.baseline);print(json.dumps({key:result[key] for key in ("status","code_commit","wall_seconds")}))
