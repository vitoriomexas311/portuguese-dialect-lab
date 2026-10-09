"""Auditable screening jobs; references never enter feature extraction."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
import resource
import signal
import time
import traceback
from pathlib import Path

import numpy as np

from .benchmark import DataError, balanced_subset, benchmark_identity, summary, validate_isolation
from .io import digest, read_committed_json, read_jsonl, revision, utcnow, write_json
from .metrics import bootstrap_f1, detection_metrics, deployed_detection_metrics
from .extended_features import build_features, routing_provenance, validate_components


@contextlib.contextmanager
def time_limit(seconds):
    def alarm_handler(signum, frame):
        raise TimeoutError(f"Training exceeded {seconds} seconds")
    old = signal.signal(signal.SIGALRM, alarm_handler)
    signal.alarm(int(seconds))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def inference_records(records):
    """Remove references and descriptive geography from the extractor inputs."""
    allowed = {"id", "path", "duration", "asr_text", "phones", "start", "end"}
    return [{key: value for key, value in r.items() if key in allowed} for r in records]


def labeled_pool_split(records, fraction=.8, seed=42):
    rng = random.Random(seed)
    labeled, pool = [], []
    # Stratification is an oracle-assisted initial research design, not acquisition.
    for label in sorted({r["label"] for r in records}):
        rows = [r for r in records if r["label"] == label]
        speakers = sorted({r["speaker_id"] for r in rows})
        rng.shuffle(speakers)
        cut = max(1, round(len(speakers) * fraction))
        selected = set(speakers[:cut])
        labeled.extend(r for r in rows if r["speaker_id"] in selected)
        pool.extend(r for r in rows if r["speaker_id"] not in selected)
    return labeled, pool


def _feature_for(spec):
    if isinstance(spec, dict):
        return spec["feature"]
    return spec.feature


def _name_for(spec):
    return spec["name"] if isinstance(spec, dict) else spec.name


def experiment(manifest, method_id, output_root="results/experiments", seed=42,
               train_limit=150, eval_limit=50, split="dev", allow_exploratory=False,
               fit_seconds=300, bootstrap=0, duration=10, labeled_fraction=.8,
               selection_file="results/selection.json", regularization=None, whisper_model=None):
    from .model_variants import normalize_overrides, scoped_feature_models
    overrides = normalize_overrides({"whisper": whisper_model} if whisper_model else {})
    if overrides and method_id != "D11":
        raise ValueError("Whisper checkpoint overrides are restricted to D11")
    with scoped_feature_models(overrides, duration):
        return _experiment(manifest, method_id, output_root, seed, train_limit, eval_limit, split, allow_exploratory,
                           fit_seconds, bootstrap, duration, labeled_fraction, selection_file, regularization, overrides)


def _experiment(manifest, method_id, output_root="results/experiments", seed=42,
               train_limit=150, eval_limit=50, split="dev", allow_exploratory=False,
               fit_seconds=300, bootstrap=0, duration=10, labeled_fraction=.8,
               selection_file="results/selection.json", regularization=None, feature_model_overrides=None):
    from . import features
    from .methods import METHODS, make_estimator
    stamp = utcnow().replace(":", "").replace("-", "").replace(".", "")
    run_id = f"{method_id}-{split}-s{seed}-{stamp}"
    destination = Path(output_root) / method_id / f"{run_id}.json"
    result = {"run_id": run_id, "method_id": method_id, "method_name": _name_for(METHODS[method_id]),
              "code_commit": revision(), "started_at": utcnow(), "status": "running",
              "seed": seed, "evaluation_split": split, "condition_seconds": duration,
              "labeled_fraction": labeled_fraction, "fit_cap_seconds": fit_seconds,
              "estimator_parameters": {} if regularization is None else {"C": regularization},
              "feature_model_overrides": feature_model_overrides or {}}
    from .model_variants import helper_sha256
    result["feature_override_helper_sha256"] = helper_sha256()
    if method_id == "D38":
        result["feature_routing"] = routing_provenance(_feature_for(METHODS[method_id]))
    write_json(destination, result)
    started = time.monotonic()
    try:
        if method_id == "D38" and regularization is not None:
            raise DataError("D38 fixes C=1 in every head; a scalar C override is unsupported")
        all_records = read_jsonl(manifest)
        validate_isolation(all_records)
        if split == "test":
            freeze_path = Path(selection_file)
            if not freeze_path.exists():
                raise DataError("Frozen-test evaluation requires results/selection.json recorded before test access")
            try:
                freeze = read_committed_json(freeze_path)
            except ValueError as exc:
                raise DataError(str(exc)) from exc
            if method_id not in freeze["finalists"] or freeze["benchmark_identity"] != benchmark_identity(all_records):
                raise DataError("Method or manifest is outside the recorded test-selection freeze")
            recipe = freeze["test_recipe"]
            if (seed not in recipe["seeds"] or duration not in recipe["duration_seconds"] or
                    labeled_fraction != recipe["labeled_fraction"] or
                    train_limit != recipe["maximum_per_label_train"] or
                    eval_limit != recipe["maximum_per_label_test"] or
                    bootstrap != recipe["bootstrap_speaker_resamples"]):
                raise DataError("Test arguments differ from the frozen seed, duration, training, or uncertainty recipe")
            if result["estimator_parameters"] != freeze.get("selected_estimator_parameters", {}).get(method_id, {}):
                raise DataError("Test estimator parameters differ from the selected validation recipe")
            if result["feature_model_overrides"] != freeze.get("selected_feature_model_overrides", {}).get(method_id, {}):
                raise DataError("Test feature checkpoint differs from the frozen validation recipe")
            selected_helper = freeze.get("selected_feature_override_helper_sha256", {}).get(method_id)
            if selected_helper and result["feature_override_helper_sha256"] != selected_helper:
                raise DataError("Test feature override helper differs from selected validation source")
            selected_routing = freeze.get("selected_feature_routing", {}).get(method_id)
            if method_id == "D38" and result.get("feature_routing") != selected_routing:
                raise DataError("D38 outer routing/estimator source differs from the frozen validation recipe")
            selected_pins = freeze.get("selected_feature_revisions", {}).get(method_id)
            if selected_pins is not None:
                features.MODEL_REVISIONS.clear(); features.MODEL_REVISIONS.update(selected_pins)
            result["selection_freeze"] = freeze
        eligibility = summary(all_records)
        eligible = sorted(k for k, v in eligibility.items() if v["primary_eligible"])
        if allow_exploratory:
            eligible = sorted(k for k, v in eligibility.items() if v["splits"]["train"]["speakers"] >= 2 and v["splits"][split]["speakers"] >= 2)
        if len(eligible) < 2:
            raise DataError("Fewer than two eligible labels; no primary dialect benchmark")
        result.update(labels=eligible, benchmark_track="exploratory" if allow_exploratory else "primary",
                      label_levels=sorted({r.get("label_level", "unspecified") for r in all_records if r["label"] in eligible}),
                      manifest_digest=digest(all_records))
        result["benchmark_identity"] = benchmark_identity(all_records)
        train = balanced_subset([r for r in all_records if r["split"] == "train" and r["label"] in eligible], train_limit, seed=42)
        evaluation = balanced_subset([r for r in all_records if r["split"] == split and r["label"] in eligible], eval_limit, seed=42)
        labeled, pool = labeled_pool_split(train, labeled_fraction, seed)
        from .context_audit import training_sources
        result["training_source_audit"] = training_sources(labeled, require_crossed=method_id in {"D17", "D18", "D20"})
        index = {label: i for i, label in enumerate(eligible)}
        records = labeled + pool + evaluation
        result.update(training_clips=len(labeled), unlabeled_pool_clips=len(pool), evaluation_clips=len(evaluation),
                      training_digest=digest([r["id"] for r in labeled]), evaluation_digest=digest([r["id"] for r in evaluation]),
                      training_speakers=len({r["speaker_id"] for r in labeled}),
                      feature=_feature_for(METHODS[method_id]))
        features.MAX_SECONDS = int(duration)
        from .feature_event_capture import capture_feature_events
        t = time.monotonic()
        with capture_feature_events(Path(".artifacts/features"), run_id) as event_capture:
            try:
                matrix, ids = build_features(inference_records(records), result["feature"], Path(".artifacts/features"))
            finally:
                result.update(event_capture.snapshot())
        if ids != [r["id"] for r in records]:
            raise DataError("Feature IDs do not align with manifest")
        result["feature_seconds"] = time.monotonic() - t
        identities = [event["identity"] for event in result["feature_events"]]
        feature_revisions = {i["model_id"]: i["revision"] for i in identities if "model_id" in i}
        if method_id == "D38":
            validate_components(identities)
        hypothesis_policy = {}
        for field in ("asr_text", "phones"):
            provenance = [r.get(field + "_provenance") for r in records if r.get(field + "_provenance")]
            if provenance:
                if len({digest(p) for p in provenance}) != 1:
                    raise DataError(f"Inconsistent {field} hypothesis generation policies")
                hypothesis_policy[field] = provenance[0]
                feature_revisions[provenance[0]["model_id"]] = provenance[0]["revision"]
        result["feature_identities"] = identities
        n, m = len(labeled), len(pool)
        X, U, E = matrix[:n], matrix[n:n+m], matrix[n+m:]
        y = np.asarray([index[r["label"]] for r in labeled])
        truth = np.asarray([index[r["label"]] for r in evaluation])
        estimator = make_estimator(method_id, len(eligible), seed)
        if regularization is not None:
            if not np.isfinite(regularization) or regularization <= 0:
                raise ValueError("Regularization C must be finite and positive")
            estimator.set_params(C=float(regularization))
        if hasattr(estimator, "fit_context"):
            estimator.fit_context(labeled)
        if method_id in {"D28", "D30"}:
            estimator.set_unlabeled(U)
        if method_id == "D29":
            if X.dtype == object:
                raise DataError("Embedding perturbation requires numeric features")
            rng = np.random.default_rng(seed)
            scale = np.maximum(X.std(axis=0), 1e-6)
            estimator.set_augmented_features(X + rng.normal(0, .02, X.shape) * scale)
            result["augmentation"] = "training-feature Gaussian jitter, 0.02 per-feature training std"
        t = time.monotonic()
        with time_limit(fit_seconds):
            estimator.fit(X, y)
        result["fit_seconds"] = time.monotonic() - t
        result["training_audit"] = {name: getattr(estimator, name) for name in
                                    ("fold_metadata_", "training_speakers_per_class_", "stacking_policy_", "pseudo_count_", "training_weight_audit_", "fusion_policy_")
                                    if hasattr(estimator, name)}
        import joblib
        model_path = Path(".artifacts/models") / f"{run_id}.joblib"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        artifact = {"estimator": estimator, "labels": eligible, "feature": result["feature"],
                    "duration": duration, "code_commit": result["code_commit"],
                    "training_digest": result["training_digest"], "feature_revisions": feature_revisions,
                    "feature_identities": identities, "hypothesis_policy": hypothesis_policy,
                    "estimator_parameters": result["estimator_parameters"]}
        artifact.update(feature_model_overrides=result["feature_model_overrides"],
                        feature_override_helper_sha256=result["feature_override_helper_sha256"],
                        feature_width=matrix.shape[1] if matrix.ndim == 2 else None)
        if method_id == "D38":
            artifact["feature_routing"] = result["feature_routing"]
        if identities:
            artifact["feature_versions"] = identities[0].get("versions", {})
            artifact["feature_implementation_sha256"] = identities[0].get("implementation_sha256")
        if split == "test":
            from .calibration import fit_temperature, apply_temperature, choose_abstention_threshold
            calibration_rows = [r for r in all_records if r["split"] == "dev" and r["label"] in eligible]
            calibration_identity={
                'ordered_id_digest':digest([r['id'] for r in calibration_rows]),
                'ordered_speaker_digest':digest([r['speaker_id'] for r in calibration_rows]),
                'speaker_set_digest':digest(sorted({r['speaker_id'] for r in calibration_rows})),
                'clips':len(calibration_rows),'speakers':len({r['speaker_id'] for r in calibration_rows}),
                'benchmark_identity':result['benchmark_identity'],
                'split':'dev','scope':'All eligible development rows; no test labels fit calibration'}
            artifact['calibration_identity']=calibration_identity
            result['calibration_identity']=calibration_identity
            with capture_feature_events(Path(".artifacts/features"), run_id + "-calibration") as calibration_capture:
                try:
                    C, cids = build_features(inference_records(calibration_rows), result["feature"], Path(".artifacts/features"))
                finally:
                    calibration_events = calibration_capture.snapshot()
                    result["calibration_feature_events"] = calibration_events["feature_events"]
                    result["calibration_feature_event_log"] = calibration_events["feature_event_log"]
            if cids != [r["id"] for r in calibration_rows]:
                raise DataError("Calibration features are misaligned")
            raw_calibration = estimator.predict_proba(C)
            calibration_truth = [index[r["label"]] for r in calibration_rows]
            calibration_speakers = [r["speaker_id"] for r in calibration_rows]
            temperature = fit_temperature(raw_calibration, calibration_truth, calibration_speakers)
            scaled = apply_temperature(raw_calibration, temperature["T"])
            threshold = choose_abstention_threshold(scaled, calibration_truth, calibration_speakers)
            artifact.update(temperature=temperature, abstention_threshold=threshold)
            result.update(temperature=temperature, abstention_threshold=threshold,
                          calibration_note="Temperature and abstention threshold reuse dev speakers; acceptance accuracy is empirical, not guaranteed.")
        joblib.dump(artifact, model_path)
        result["model_artifact"] = str(model_path)
        result["model_artifact_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
        t = time.monotonic()
        probabilities = np.asarray(estimator.predict_proba(E), dtype=float)
        result["predict_seconds"] = time.monotonic() - t
        if hasattr(estimator, "classes_"):
            aligned = np.zeros((len(E), len(eligible)))
            aligned[:, np.asarray(estimator.classes_, dtype=int)] = probabilities
            probabilities = aligned
        if "temperature" in artifact:
            from .calibration import apply_temperature
            probabilities = apply_temperature(probabilities, artifact["temperature"]["T"])
        result["confidence_status"] = "development-temperature-scaled" if "temperature" in artifact else "uncalibrated"
        result["metrics"] = detection_metrics(truth, probabilities, [r["speaker_id"] for r in evaluation], eligible)
        result["closed_set_metrics"] = result["metrics"]
        result["metric_definitions"] = {
            "metrics": "legacy closed-set argmax scores; identical to closed_set_metrics; validation ranking remains unchanged",
            "deployed_metrics": "separate fixed development-selected threshold; every abstention is an error, with accepted-only accuracy separate",
        }
        cutoff = artifact.get("abstention_threshold", {}).get("threshold")
        if cutoff is not None:
            result["deployed_metrics"] = deployed_detection_metrics(truth, probabilities, [r["speaker_id"] for r in evaluation], eligible, cutoff)
            result["deployed_metrics"]["threshold_source"] = "stored policy selected on development data; not fitted on evaluation labels"
        else:
            result["deployed_metrics"] = None
        if bootstrap:
            result["confidence_interval"] = bootstrap_f1(truth, probabilities, [r["speaker_id"] for r in evaluation], eligible, bootstrap, seed)
            if cutoff is not None:
                result["deployed_confidence_interval"] = bootstrap_f1(truth, probabilities, [r["speaker_id"] for r in evaluation], eligible, bootstrap, seed, threshold=cutoff)
        # Anonymous IDs and probabilities only: no audio or reference text in Git.
        result["predictions"] = [{"id_hash": digest(r["id"])[:20], "speaker_hash": digest(r["speaker_id"])[:20],
                                  "reference": r["label"], "probabilities": p.tolist(),
                                  **({"accepted": bool(p.max() >= cutoff), "deployed_prediction": eligible[int(p.argmax())] if p.max() >= cutoff else None} if cutoff is not None else {})}
                                 for r, p in zip(evaluation, probabilities)]
        result["status"] = "completed"
        result["evaluation_audio_seconds"] = sum(min(float(r["duration"]), duration) for r in evaluation)
        result["pipeline_wall_seconds_per_eval_audio_second"] = (
            result["feature_seconds"] + result["predict_seconds"]) / max(result["evaluation_audio_seconds"], 1e-9)
        result["latency_note"] = "Feature wall time includes training and evaluation extraction and may use cache; not an inference-only latency benchmark."
    except Exception as exc:
        name = type(exc).__name__
        if isinstance(exc, TimeoutError):
            status = "timed_out"
        elif isinstance(exc, DataError) or name in {"MethodDataUnavailable", "DataUnavailable"} or str(exc).startswith("blocked_data:"):
            status = "blocked_data"
        elif isinstance(exc, (ImportError, ModuleNotFoundError)) or name in {"FeatureUnavailable", "MethodUnavailable"} or str(exc).startswith("blocked_dependency:"):
            status = "blocked_dependency"
        else:
            status = "failed"
        result.update(status=status, error_type=name, error=str(exc), traceback=traceback.format_exc())
    result.update(finished_at=utcnow(), wall_seconds=time.monotonic()-started,
                  peak_process_memory_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    write_json(destination, result)
    print(json.dumps({k: v for k, v in result.items() if k in {"run_id", "status", "error", "metrics", "wall_seconds"}}, indent=2))
    return result, destination


def freeze_selection(manifest, count=3, selection_file="results/selection.json", allow_exploratory=False):
    """Select from the largest matched validation cohort and prohibit overwrites."""
    from .reporting import report
    report()
    destination = Path(selection_file)
    if destination.exists():
        raise FileExistsError("Selection is already frozen; start a new versioned campaign to change it")
    all_rows = read_jsonl(manifest)
    info = summary(all_rows)
    labels = sorted(k for k, v in info.items() if v["primary_eligible"])
    if allow_exploratory:
        labels = sorted(k for k, v in info.items() if v["splits"]["train"]["speakers"] >= 2 and v["splits"]["dev"]["speakers"] >= 2)
    expected_train = balanced_subset([r for r in all_rows if r["split"] == "train" and r["label"] in labels], 150, seed=42)
    expected_train, _ = labeled_pool_split(expected_train, .8, 42)
    expected_dev = balanced_subset([r for r in all_rows if r["split"] == "dev" and r["label"] in labels], 50, seed=42)
    train_digest = digest([r["id"] for r in expected_train])
    eval_digest = digest([r["id"] for r in expected_dev])
    runs = []
    for path in Path("results/experiments").glob("D*/*.json"):
        r = json.loads(path.read_text())
        if (r.get("status") == "completed" and r.get("evaluation_split") == "dev" and
                r.get("labels") == labels and r.get("training_digest") == train_digest and
                r.get("evaluation_digest") == eval_digest and r.get("seed") == 42 and
                r.get("condition_seconds") == 10 and r.get("labeled_fraction") == .8):
            runs.append(r)
    if not runs:
        raise DataError("No completed matched validation cohort")
    # Repeated identical jobs do not give a method multiple finalist slots.
    best_by_method = {}
    for r in sorted(runs, key=lambda x: x["started_at"]):
        mid = r["method_id"]
        if mid not in best_by_method or r["metrics"]["speaker_balanced_macro_f1"] > best_by_method[mid]["metrics"]["speaker_balanced_macro_f1"]:
            best_by_method[mid] = r
    runs = list(best_by_method.values())
    best_score = max(r["metrics"]["speaker_balanced_macro_f1"] for r in runs)
    # Predeclared near-tie rule applies to validation winner, not to held-out test.
    near = [r for r in runs if best_score-r["metrics"]["speaker_balanced_macro_f1"] < .005]
    from .costs import feature_cost
    cost_path = Path("results/infrastructure/feature-costs.json")
    cost_table = json.loads(cost_path.read_text()) if cost_path.exists() else {}
    costs = {}
    for r in near:
        estimate = feature_cost(r["feature"], cost_table, identities=r.get("feature_identities", []))
        if estimate["known"]:
            costs[r["method_id"]] = estimate["estimated_rtf"] + r["predict_seconds"] / max(r.get("evaluation_audio_seconds", 0), 1e-9)
    known_near = [r for r in near if r["method_id"] in costs]
    winner = min(known_near, key=lambda r: costs[r["method_id"]]) if known_near else max(near, key=lambda r: r["metrics"]["speaker_balanced_macro_f1"])
    ordered = [winner] + sorted([r for r in runs if r["method_id"] != winner["method_id"]],
                               key=lambda r: r["metrics"]["speaker_balanced_macro_f1"], reverse=True)
    selected = ordered[:count]
    record = {"created_at": utcnow(), "code_commit": revision(), "manifest_digest": digest(read_jsonl(manifest)),
              "benchmark_identity": benchmark_identity(read_jsonl(manifest)),
              "benchmark_track": "exploratory" if allow_exploratory else "primary",
              "finalists": [r["method_id"] for r in selected], "validation_winner": winner["method_id"],
              "selected_estimator_parameters": {r["method_id"]: r.get("estimator_parameters", {}) for r in selected},
              "selected_feature_model_overrides": {r["method_id"]: r.get("feature_model_overrides", {}) for r in selected},
              "selected_feature_override_helper_sha256": {r["method_id"]: r.get("feature_override_helper_sha256") for r in selected},
              "selected_feature_routing": {r["method_id"]: r.get("feature_routing") for r in selected},
              "selected_feature_revisions": {r["method_id"]: {identity["model_id"]: identity["revision"] for identity in r.get("feature_identities", []) if "model_id" in identity} for r in selected},
              "selection_run_ids": [r["run_id"] for r in selected],
              "near_tie_estimated_frontend_plus_classifier_rtf": costs,
              "test_recipe": {"seeds": [17, 42, 73], "duration_seconds": [3, 10, 30],
                              "labeled_fraction": .8, "maximum_per_label_train": 10000,
                              "maximum_per_label_test": 10000, "bootstrap_speaker_resamples": 1000},
              "notes": ["Test performance cannot change this campaign's selected recipe.",
                        "Near ties within 0.005 validation macro-F1 favor uncached frontend cost plus classifier inference estimate; cached extraction time is excluded.",
                        "Unknown frontend cost cannot win a speed tie. Estimates exclude model loading and shared audio I/O; see feature-cost evidence."]}
    write_json(destination, record)
    return record
