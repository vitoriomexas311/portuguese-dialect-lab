"""Training-only grouped C tuning from existing immutable feature caches."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .benchmark import DataError, balanced_subset, validate_isolation
from .io import digest, read_jsonl, revision, utcnow, write_json
from .metrics import detection_metrics
from .runner import inference_records, labeled_pool_split, time_limit

C_GRID = (.001, .01, .1, 1., 10.)
ALLOWED_METHODS = ("D11", "D09", "D02", "D33", "D27")


class CacheUnavailable(RuntimeError):
    pass


def load_cached_features(records, name, cache_dir):
    """Read verified existing cache objects only; never compute or load a model."""
    from . import features
    if name == "multi_encoder":
        parts = [load_cached_features(records, part, cache_dir) for part in ("xlsr", "wavlm", "whisper")]
        if any(part[1] != parts[0][1] for part in parts):
            raise DataError("Composite cached feature row alignment failed")
        return np.concatenate([part[0] for part in parts], axis=1), parts[0][1], {
            "feature": name, "components": [part[2] for part in parts]}
    if name not in {"mfcc", "xlsr", "wavlm", "whisper"}:
        raise CacheUnavailable("Cache-only tuning supports MFCC and declared frozen encoder features only")
    features.MAX_SECONDS = 10
    identity = features._identity(name)
    identity_json = json.dumps(identity, sort_keys=True)
    width = sum(features.FEATURE_BLOCKS[name])
    values, missing = [], []
    for record in records:
        segment = json.dumps({"start": record.get("start", 0), "end": record.get("end")}, sort_keys=True)
        key = hashlib.sha256((identity_json + features._digest(Path(record["path"])) + segment).encode()).hexdigest()
        cache_path = Path(cache_dir) / f"{key}.npz"
        sidecar = cache_path.with_suffix(".json")
        if not cache_path.is_file() or not sidecar.is_file():
            missing.append(record["id"])
            continue
        if json.loads(sidecar.read_text()) != identity:
            raise CacheUnavailable("Cached feature sidecar identity mismatch")
        with np.load(cache_path, allow_pickle=False) as saved:
            value = saved["features"]
        if value.shape != (width,) or not np.isfinite(value).all():
            raise CacheUnavailable("Invalid cached feature shape or nonfinite values")
        values.append(value)
    if missing:
        raise CacheUnavailable(f"{len(missing)} required cache objects missing; no encoder was loaded or audio features computed")
    if not values:
        raise DataError("No cached training feature rows")
    return np.stack(values).astype(np.float32), [r["id"] for r in records], identity


def tune_C(X, y, records, method, seed=42, grid=C_GRID):
    """Choose C entirely within labeled training speaker groups."""
    from .methods import make_estimator
    if method not in ALLOWED_METHODS:
        raise ValueError(f"Unsupported tuning method {method}")
    X, y = np.asarray(X), np.asarray(y, dtype=int)
    if X.ndim != 2 or len(X) != len(y) or len(records) != len(y):
        raise DataError("Training feature, target and metadata rows must align")
    classes = np.unique(y)
    if len(classes) < 2 or set(classes) != set(range(len(classes))):
        raise DataError("At least two contiguous integer classes required")
    groups = np.asarray([r.get("speaker_id") for r in records])
    if any(not g for g in groups):
        raise DataError("Missing training speaker group")
    support = {int(k): len(set(groups[y == k])) for k in classes}
    if min(support.values()) < 3:
        raise DataError("Three independent training speakers per class are required")
    for group in np.unique(groups):
        if len(np.unique(y[groups == group])) != 1:
            raise DataError("A training speaker has inconsistent labels")
    grid = tuple(sorted(set(float(c) for c in grid)))
    if not grid or any(not np.isfinite(c) or c <= 0 for c in grid):
        raise ValueError("C grid must contain finite positive values")
    splits = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed).split(X, y, groups))
    folds = []
    for fold, (train, holdout) in enumerate(splits):
        if set(y[train]) != set(classes) or set(y[holdout]) != set(classes):
            raise DataError("Every grouped training/validation fold must contain every class")
        a, b = set(groups[train]), set(groups[holdout])
        if a & b:
            raise DataError("Speaker leakage in tuning folds")
        folds.append({"fold": fold, "training_clips": len(train), "validation_clips": len(holdout),
                      "training_speakers": len(a), "validation_speakers": len(b),
                      "training_speaker_digest": digest(sorted(a)), "validation_speaker_digest": digest(sorted(b)),
                      "training_digest": digest([records[i]["id"] for i in train]),
                      "validation_digest": digest([records[i]["id"] for i in holdout]), "speaker_overlap": False})
    candidates = []
    for C in grid:
        scores, timings = [], []
        for train, holdout in splits:
            estimator = make_estimator(method, len(classes), seed)
            estimator.set_params(C=C)
            started = time.monotonic()
            # Adapter owns its scaler, fitted separately inside every fold.
            estimator.fit(X[train], y[train])
            probabilities = estimator.predict_proba(X[holdout])
            metrics = detection_metrics(y[holdout], probabilities, groups[holdout], [str(k) for k in classes])
            scores.append(metrics["speaker_balanced_macro_f1"])
            timings.append(time.monotonic() - started)
        candidates.append({"C": C, "fold_macro_f1": scores, "mean_macro_f1": float(np.mean(scores)),
                           "min_macro_f1": float(np.min(scores)), "max_macro_f1": float(np.max(scores)),
                           "fold_wall_seconds": timings})
    selected = max(candidates, key=lambda item: (item["mean_macro_f1"], -item["C"]))
    return {"selected_C": selected["C"], "parameter_overrides": {"C": selected["C"]},
            "selection_metric": "mean three-fold speaker-balanced macro-F1 on labeled training speakers",
            "tie_rule": "equal mean macro-F1 prefers smaller C (stronger regularization)",
            "folds": folds, "training_speakers_per_class": support, "candidates": candidates,
            "development_or_test_used": False, "new_method_count": 0}


def run_tuning(manifest, method, feature=None, output="results/tuning"):
    from .methods import METHODS
    if method not in ALLOWED_METHODS:
        raise ValueError(f"Method must be one of {ALLOWED_METHODS}")
    expected = METHODS[method]["feature"]
    if feature is not None and feature != expected:
        raise ValueError(f"Feature must match {method}'s registered feature {expected}")
    feature = expected
    started = time.monotonic()
    stamp = utcnow().replace(":", "").replace("-", "").replace(".", "")
    destination = Path(output)
    if destination.suffix != ".json":
        destination = destination / f"{method}-train-grouped-C-s42-{stamp}.json"
    result = {"method_id": method, "feature": feature, "code_commit": revision(), "started_at": utcnow(),
              "seed": 42, "condition_seconds": 10, "C_grid": list(C_GRID), "status": "running",
              "training_per_label_cap": 150, "labeled_fraction": .8, "cache_only": True,
              "policy": "training-only tuning; no new independent method and no outer development quality claim"}
    write_json(destination, result)
    try:
        rows = read_jsonl(manifest)
        validate_isolation(rows)  # Structural identity/split checks only.
        training_rows = [r for r in rows if r["split"] == "train"]
        labels = sorted({r["label"] for r in training_rows})
        train = balanced_subset(training_rows, 150, seed=42)
        labeled, pool = labeled_pool_split(train, .8, 42)
        result.update(labels=labels, manifest_digest=digest(rows), training_digest=digest([r["id"] for r in labeled]),
                      training_clips=len(labeled), training_speakers=len({r["speaker_id"] for r in labeled}),
                      excluded_unlabeled_pool_clips=len(pool),
                      label_set_policy="labels observed in training partition only",
                      partition_policy="current runner labeled_pool_split; group policy recorded in code commit")
        matrix, ids, identity = load_cached_features(inference_records(labeled), feature, ".artifacts/features")
        if ids != [r["id"] for r in labeled]:
            raise DataError("Cached feature row alignment failed")
        result["feature_identity"] = identity
        index = {label: i for i, label in enumerate(labels)}
        y = np.array([index[r["label"]] for r in labeled])
        with time_limit(300):
            result.update(tune_C(matrix, y, [{"id": r["id"], "speaker_id": r["speaker_id"]} for r in labeled], method))
        result["status"] = "completed"
    except Exception as exc:
        dependency = isinstance(exc, (CacheUnavailable, ImportError, ModuleNotFoundError)) or type(exc).__name__ == "FeatureUnavailable"
        status = "blocked_dependency" if dependency else "blocked_data" if isinstance(exc, DataError) else "timed_out" if isinstance(exc, TimeoutError) else "failed"
        result.update(status=status, error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    result.update(finished_at=utcnow(), wall_seconds=time.monotonic() - started)
    write_json(destination, result)
    print(json.dumps({"output": str(destination), "status": result["status"], "selected_C": result.get("selected_C"), "error": result.get("error")}, indent=2))
    return result, destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--method", choices=ALLOWED_METHODS, required=True)
    parser.add_argument("--feature")
    parser.add_argument("--output", default="results/tuning")
    args = parser.parse_args()
    result, _ = run_tuning(args.manifest, args.method, args.feature, args.output)
    if result["status"] != "completed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
