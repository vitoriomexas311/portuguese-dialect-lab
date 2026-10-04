"""Cheap dev-only confound diagnostics; these are not D01-D30 detectors."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import unicodedata

import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .benchmark import DataError, balanced_subset, benchmark_identity, summary, validate_isolation
from .io import digest, read_jsonl, revision, utcnow, write_json
from .metrics import detection_metrics, speaker_weights
from .runner import labeled_pool_split

HEADER_NUMERIC = ["duration_seconds", "sample_rate", "channels"]
HEADER_CATEGORICAL = ["subtype", "format"]
SIGNAL_NUMERIC = ["rms", "mean_absolute", "peak_absolute", "zero_crossing_rate", "clipping_fraction"]


def metadata_features(records, include_signal=False):
    """Read audio headers/optional <=10 seconds; no identity or label features."""
    output = []
    for record in records:
        info = sf.info(record["path"])
        row = {"duration_seconds": min(float(info.duration), 10),
               "sample_rate": float(info.samplerate), "channels": float(info.channels),
               "subtype": info.subtype, "format": info.format}
        if include_signal:
            with sf.SoundFile(record["path"]) as stream:
                audio = stream.read(frames=10 * stream.samplerate, dtype="float32", always_2d=True).mean(axis=1)
            if not len(audio) or not np.isfinite(audio).all():
                raise DataError("Empty/nonfinite audio in nuisance diagnostic")
            absolute = np.abs(audio)
            row.update(rms=float(np.sqrt(np.mean(audio.astype(float) ** 2))),
                       mean_absolute=float(absolute.mean()), peak_absolute=float(absolute.max()),
                       zero_crossing_rate=float(np.mean(np.signbit(audio[1:]) != np.signbit(audio[:-1]))) if len(audio) > 1 else 0.,
                       clipping_fraction=float(np.mean(absolute >= .999)))
        output.append(row)
    return pd.DataFrame(output)


def _metadata_model(include_signal, seed):
    numeric = HEADER_NUMERIC + (SIGNAL_NUMERIC if include_signal else [])
    processing = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), HEADER_CATEGORICAL),
    ])
    return Pipeline([("processing", processing), ("model", LogisticRegression(C=1, class_weight="balanced", max_iter=400, random_state=seed))])


def training_prior(y, speakers, n_classes):
    y = np.asarray(y, dtype=int)
    counts = np.bincount(y, weights=speaker_weights(speakers), minlength=n_classes)
    return counts / counts.sum()


def baseline_probabilities(y_train, train_speakers, n_classes, n_eval, seed=42):
    """Only training annotations define majority/prior/random baselines."""
    prior = training_prior(y_train, train_speakers, n_classes)
    majority = np.zeros((n_eval, n_classes)); majority[:, int(prior.argmax())] = 1
    random_labels = np.random.default_rng(seed).choice(n_classes, size=n_eval, p=prior)
    return {"majority": majority, "stratified_random": np.eye(n_classes)[random_labels],
            "constant_prior": np.tile(prior, (n_eval, 1))}, prior


def reference_overlap(train, dev):
    def normalize(text):
        return " ".join(unicodedata.normalize("NFKC", str(text)).casefold().split())
    train_text = [normalize(r.get("text") or "") for r in train]
    dev_text = [normalize(r.get("text") or "") for r in dev]
    available = {s for s in train_text if s}
    overlap = [bool(s and s in available) for s in dev_text]
    return {"train_reference_available": sum(bool(s) for s in train_text),
            "dev_reference_available": sum(bool(s) for s in dev_text),
            "train_unique_reference_texts": len(available),
            "dev_unique_reference_texts": len({s for s in dev_text if s}),
            "dev_clips_with_exact_train_prompt": sum(overlap),
            "dev_exact_prompt_overlap_fraction": sum(overlap) / len(dev_text) if dev_text else None,
            "normalization": "NFKC, casefold and whitespace collapse; no test reference supplied to overlap diagnostic"}


def matched_cohort(manifest, benchmark_evidence="results/data/benchmark.json", train_limit=150, eval_limit=50, seed=42,
                   allow_exploratory=False):
    """Use frozen eligibility; match runner's sampling and labeled-pool split."""
    # Manifest test metadata may be validated for structural isolation, but no
    # test path is opened and no test annotation enters a control fit/score.
    records = read_jsonl(manifest)
    validate_isolation(records)
    if allow_exploratory:
        eligibility = summary(records)
        labels = sorted(label for label, item in eligibility.items()
                        if item["splits"]["train"]["speakers"] >= 2
                        and item["splits"]["dev"]["speakers"] >= 2)
    else:
        # Preserve the existing national/default frozen-evidence selection.
        with open(benchmark_evidence) as stream:
            evidence = json.load(stream)
        labels = sorted(label for label, item in evidence["labels"].items() if item["primary_eligible"])
    if len(labels) < 2:
        raise DataError("At least two eligible labels are required; exploratory eligibility needs explicit opt-in")
    train = balanced_subset([r for r in records if r["split"] == "train" and r["label"] in labels], train_limit, seed=42)
    dev = balanced_subset([r for r in records if r["split"] == "dev" and r["label"] in labels], eval_limit, seed=42)
    labeled, pool = labeled_pool_split(train, fraction=.8, seed=seed)
    if not labeled or not dev:
        raise DataError("Empty matched training or development cohort")
    if {r["label"] for r in labeled} != set(labels) or {r["label"] for r in dev} != set(labels):
        raise DataError("Every frozen class must occur in matched training and development cohorts")
    return labels, labeled, pool, dev, digest(records), benchmark_identity(records)


def run_controls(manifest=".artifacts/data/benchmark.jsonl", output_dir="results/controls", seed=42,
                 benchmark_evidence="results/data/benchmark.json", include_signal=True, allow_exploratory=False):
    started = time.monotonic()
    labels, train, pool, dev, manifest_digest, identity = matched_cohort(
        manifest, benchmark_evidence, seed=seed, allow_exploratory=allow_exploratory)
    index = {label: k for k, label in enumerate(labels)}
    y = np.array([index[r["label"]] for r in train]); truth = np.array([index[r["label"]] for r in dev])
    train_speakers = [r["speaker_id"] for r in train]; dev_speakers = [r["speaker_id"] for r in dev]
    result = {"created_at": utcnow(), "code_commit": revision(), "seed": seed, "evaluation_split": "dev",
              "labels": labels, "manifest_digest": manifest_digest,
              "benchmark_identity": identity, "benchmark_track": "exploratory" if allow_exploratory else "primary",
              "sampling": {"maximum_per_label_train_before_group_mask": 150,
                           "maximum_per_label_dev": 50, "balanced_subset_seed": 42,
                           "labeled_group_fraction": .8, "labeled_group_seed": seed},
              "label_levels": sorted({r.get("label_level", "unspecified") for r in train + dev}),
              "label_provenance": sorted({r.get("label_provenance", "unknown") for r in train + dev}),
              "training_digest": digest([r["id"] for r in train]), "evaluation_digest": digest([r["id"] for r in dev]),
              "training_clips": len(train), "pool_clips_excluded": len(pool), "evaluation_clips": len(dev),
              "training_speakers": len(set(train_speakers)), "evaluation_speakers": len(set(dev_speakers)),
              "controls": {}, "reference_prompt_overlap": reference_overlap(train, dev),
              "method_count_policy": "diagnostics only; excluded from D01-D30 and supplemental detector counts",
              "limitations": ["Labels retain manifest annotation provenance; these diagnostics do not establish independently adjudicated dialect ground truth.",
                              "Supplied speaker/group keys are corpus proxies; these controls do not verify real-world speaker identity across accounts or sources.",
                              "Exploratory eligibility, when explicitly enabled, requires only two train and two dev speaker groups per class and does not satisfy primary data thresholds.",
                              "Strong nuisance or oracle-text predictability flags alternative signals; it does not prove the audio detector uses them.",
                              "Weak diagnostic performance cannot rule out nonlinear, unmeasured or distribution-dependent confounds.",
                              "No test audio is opened and no test annotation enters a diagnostic fit or score; frozen manifest metadata is used only for isolation and identity."]}
    baselines, prior = baseline_probabilities(y, train_speakers, len(labels), len(dev), seed)
    result["training_speaker_weighted_prior"] = dict(zip(labels, prior.tolist()))
    for name, probabilities in baselines.items():
        result["controls"][name] = {"status": "completed", "deployable_detector": False,
                                     "metrics": detection_metrics(truth, probabilities, dev_speakers, labels)}
    random_f1 = []
    for random_seed in range(seed, seed + 20):
        probabilities = baseline_probabilities(y, train_speakers, len(labels), len(dev), random_seed)[0]["stratified_random"]
        random_f1.append(detection_metrics(truth, probabilities, dev_speakers, labels)["speaker_balanced_macro_f1"])
    result["controls"]["stratified_random"]["randomization_only_summary"] = {
        "seeds": list(range(seed, seed + 20)), "macro_f1_mean": float(np.mean(random_f1)),
        "macro_f1_std": float(np.std(random_f1)), "not_a_data_uncertainty_interval": True}
    for include_audio in ([False, True] if include_signal else [False]):
        name = "header_plus_signal_nuisance" if include_audio else "header_nuisance"
        t = time.monotonic()
        try:
            # No speaker ID, source name, geography, filename or reference text.
            tables = metadata_features([{"path": r["path"]} for r in train + dev], include_audio)
            model = _metadata_model(include_audio, seed).fit(tables.iloc[:len(train)], y)
            probabilities = model.predict_proba(tables.iloc[len(train):])
            result["controls"][name] = {"status": "completed", "deployable_detector": False,
                                         "features": list(tables.columns), "metrics": detection_metrics(truth, probabilities, dev_speakers, labels),
                                         "wall_seconds": time.monotonic() - t}
        except Exception as exc:
            result["controls"][name] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    t = time.monotonic()
    try:
        if any(not isinstance(r.get("text"), str) or not r["text"].strip() for r in train + dev):
            raise DataError("Missing reference text: do not change the matched cohort to rescue this diagnostic")
        oracle = Pipeline([("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), max_features=20000, sublinear_tf=True)),
                           ("model", LogisticRegression(C=2, class_weight="balanced", max_iter=400, random_state=seed))])
        oracle.fit([r["text"] for r in train], y)
        probabilities = oracle.predict_proba([r["text"] for r in dev])
        result["controls"]["oracle_reference_text"] = {
            "status": "completed", "deployable_detector": False, "oracle_reference_input": True,
            "warning": "ORACLE diagnostic consumes ground-truth Portuguese transcript; prohibited as a detector inference feature.",
            "metrics": detection_metrics(truth, probabilities, dev_speakers, labels), "wall_seconds": time.monotonic() - t}
    except Exception as exc:
        result["controls"]["oracle_reference_text"] = {"status": "blocked_data" if isinstance(exc, DataError) else "failed", "error": f"{type(exc).__name__}: {exc}"}
    result.update(finished_at=utcnow(), wall_seconds=time.monotonic() - started)
    stamp = result["created_at"].replace(":", "").replace("-", "").replace(".", "")
    destination = Path(output_dir) / f"confound-controls-s{seed}-{stamp}.json"
    write_json(destination, result)
    print(json.dumps({"output": str(destination), "controls": {k: {"status": v["status"], "f1": v.get("metrics", {}).get("speaker_balanced_macro_f1")} for k, v in result["controls"].items()}}, indent=2))
    return result, destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=".artifacts/data/benchmark.jsonl")
    parser.add_argument("--output-dir", default="results/controls")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--benchmark-evidence", default="results/data/benchmark.json")
    parser.add_argument("--no-signal", action="store_true")
    parser.add_argument("--allow-exploratory", action="store_true",
                        help="Explicit opt-in: require >=2 train and dev speaker groups per class, matching runner exploratory eligibility")
    args = parser.parse_args()
    run_controls(args.manifest, args.output_dir, args.seed, args.benchmark_evidence, not args.no_signal,
                 args.allow_exploratory)


if __name__ == "__main__":
    main()
