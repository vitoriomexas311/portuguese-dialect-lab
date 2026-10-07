"""Retrospective label-reveal experiments with matched duration budgets."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from scipy.special import xlogy
from sklearn.cluster import kmeans_plusplus
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances_argmin_min
from scipy.integrate import trapezoid

from .benchmark import balanced_subset, benchmark_identity, summary, validate_isolation
from .features import build_features
from .io import digest, read_jsonl, revision, utcnow, write_json
from .metrics import detection_metrics
from .runner import inference_records

STRATEGIES = ("random", "entropy", "margin", "coreset", "committee", "badge")


def _fit(X, y, seed):
    scaler = StandardScaler().fit(X)
    model = LogisticRegression(C=1, max_iter=1000, class_weight="balanced", random_state=seed).fit(scaler.transform(X), y)
    return scaler, model


def _score_order(strategy, X, labeled, pool, y_revealed, probabilities, rng, seed, committee_probabilities=None):
    """Only revealed labels enter this selector; no oracle or evaluation labels."""
    if strategy == "random":
        return rng.permutation(len(pool))
    if strategy == "entropy":
        scores = -xlogy(probabilities, probabilities).sum(axis=1)
    elif strategy == "margin":
        top = np.sort(probabilities, axis=1)[:, -2:]
        scores = -(top[:, 1] - top[:, 0])
    elif strategy == "coreset":
        _, distances = pairwise_distances_argmin_min(X[pool], X[labeled])
        distances = distances ** 2
        # Greedy farthest-first ordering recalculates coverage after each choice.
        order, available = [], np.ones(len(pool), dtype=bool)
        for _ in pool:
            i = int(np.argmax(np.where(available, distances, -np.inf)))
            order.append(i); available[i] = False
            distances = np.minimum(distances, ((X[pool] - X[pool[i]]) ** 2).sum(axis=1))
        return np.asarray(order)
    elif strategy == "committee":
        if committee_probabilities is None:
            predictions = []
            for member in range(3):
                model = LogisticRegression(C=(.1, 1, 10)[member], max_iter=1000, class_weight="balanced", random_state=seed + member)
                model.fit(X[labeled], y_revealed)
                predictions.append(model.predict_proba(X[pool]))
            pp = np.asarray(predictions)
        else:
            pp = np.asarray(committee_probabilities)
            if pp.shape != (3, len(pool), probabilities.shape[1]) or not np.allclose(pp.mean(axis=0), probabilities, atol=1e-6):
                raise ValueError("Acquisition committee must reproduce actual D27 ensemble probabilities")
        scores = (-xlogy(pp.mean(axis=0), pp.mean(axis=0)).sum(axis=1)
                  + xlogy(pp, pp).sum(axis=2).mean(axis=0))
    elif strategy == "badge":
        residual = probabilities.copy()
        residual[np.arange(len(pool)), probabilities.argmax(axis=1)] -= 1
        # Fixed random projection avoids enormous gradient embeddings; no labels fitted.
        projection = np.random.default_rng(0).normal(size=(X.shape[1], min(128, X.shape[1]))) / np.sqrt(min(128, X.shape[1]))
        z = X[pool] @ projection
        gradients = np.einsum("nc,nd->ncd", residual, z).reshape(len(pool), -1)
        # k-means++ order is a diverse batch. Acquisition then applies equal duration caps.
        _, chosen = kmeans_plusplus(gradients, n_clusters=min(len(pool), 100), random_state=seed)
        remaining = np.setdiff1d(np.arange(len(pool)), chosen)
        return np.concatenate([chosen, rng.permutation(remaining)])
    else:
        raise ValueError(strategy)
    return np.argsort(-scores, kind="stable")


def _duration_batch(order, pool, records, seconds):
    """Acquire whole speaker groups; labels are constant per supplied speaker.

    All retained audio from a queried speaker is charged once and revealed
    together. Records passed here contain only speaker and duration metadata.
    """
    chosen, total = [], 0.0
    groups = {}
    for idx in pool:
        groups.setdefault(records[int(idx)]["speaker_id"], []).append(int(idx))
    seen = set()
    for offset in order:
        idx = int(pool[int(offset)])
        speaker = records[idx]["speaker_id"]
        if speaker in seen:
            continue
        seen.add(speaker)
        group = groups[speaker]
        duration = sum(min(float(records[i]["duration"]), 10) for i in group)
        if total + duration <= seconds + 1e-8:
            chosen.extend(group); total += duration
    return chosen


def simulate(manifest, feature="xlsr_mean", train_limit=150, eval_limit=50, seeds=(17, 42, 73), allow_exploratory=False,
             detector_method=None):
    if detector_method not in {None, "D27"} or detector_method == "D27" and feature != "multi_encoder":
        raise ValueError("Optional detector_method D27 requires feature=multi_encoder; default legacy detector is unchanged")
    rows = read_jsonl(manifest)
    validate_isolation(rows)
    labels = sorted(k for k, v in summary(rows).items() if v["primary_eligible"])
    if allow_exploratory:
        labels = sorted(k for k, v in summary(rows).items() if v["splits"]["train"]["speakers"] >= 2 and v["splits"]["dev"]["speakers"] >= 2)
    if len(labels) < 2:
        raise ValueError("Two eligible labels required for the explicitly selected benchmark track")
    train = balanced_subset([r for r in rows if r["split"] == "train" and r["label"] in labels], train_limit)
    dev = balanced_subset([r for r in rows if r["split"] == "dev" and r["label"] in labels], eval_limit)
    feature_audit = None
    if detector_method is None:
        matrix, ids = build_features(inference_records(train + dev), feature, Path(".artifacts/features"))
    else:
        from .active_fusion import cached_multi_features, ActiveCacheUnavailable
        try:
            matrix, ids, feature_audit = cached_multi_features(inference_records(train + dev), Path(".artifacts/features"), build_features)
        except ActiveCacheUnavailable as exc:
            failed_root = Path("results/active") / f"{benchmark_identity(rows)[:12]}-{feature}-D27"
            stamp = utcnow().replace(":", "").replace("-", "").replace(".", "")
            write_json(failed_root / f"cache-preflight-failed-{stamp}.json", {
                "status": "blocked_cache_only", "detector_method": "D27", "simulation": True,
                "code_commit": revision(), "feature_audit": exc.audit, "error": str(exc)})
            raise
    if ids != [r["id"] for r in train + dev]:
        raise ValueError("Feature rows are not aligned with active-learning manifest")
    X, E = matrix[:len(train)], matrix[len(train):]
    label_map = {name: i for i, name in enumerate(labels)}
    # The oracle exists only in the simulation runner, not in acquisition functions.
    oracle = np.asarray([label_map[r["label"]] for r in train])
    truth = np.asarray([label_map[r["label"]] for r in dev])
    durations = np.asarray([min(float(r["duration"]), 10) for r in train])
    total_seconds = durations.sum()
    identity = benchmark_identity(rows)
    output_root = Path("results/active") / f"{identity[:12]}-{feature}"
    if detector_method == "D27":
        output_root = output_root.with_name(output_root.name + "-D27")
    run_stamp = utcnow().replace(":", "").replace("-", "").replace(".", "")
    metadata = [{"speaker_id": r["speaker_id"], "duration": r["duration"]} for r in train]
    for seed in seeds:
        rng = np.random.default_rng(seed)
        # Explicit oracle-assisted balanced initial seed; all strategies receive the same set.
        seed_speakers = []
        for c in range(len(labels)):
            candidates = sorted({train[i]["speaker_id"] for i in np.where(oracle == c)[0]})
            seed_speakers.append(str(rng.choice(candidates)))
        initial = [i for i, r in enumerate(train) if r["speaker_id"] in seed_speakers]
        remaining = np.asarray([i for i in range(len(train)) if i not in initial])
        initial.extend(_duration_batch(rng.permutation(len(remaining)), remaining, metadata, max(0, .1 * total_seconds - durations[initial].sum())))
        for strategy in STRATEGIES:
            started = time.monotonic()
            rng = np.random.default_rng(seed)
            selected = list(initial)
            result = {"strategy": strategy, "seed": seed, "code_commit": revision(), "feature": feature,
                      "created_at": utcnow(), "simulation": True, "status": "running", "labels": labels,
                      "benchmark_identity": identity, "benchmark_track": "exploratory" if allow_exploratory else "primary",
                      "initial_seed_digest": digest(sorted(train[i]["id"] for i in initial)),
                      "evaluation_digest": digest([r["id"] for r in dev]), "pool_seconds": float(total_seconds), "rounds": [],
                      "notes": ["Existing verified corpus labels revealed only after selection.",
                                "Initial seed deliberately contains each class; this uses an oracle-assisted research setup.",
                                "Queries reveal whole speaker groups and charge all retained audio from that speaker once.",
                                "Duration targets are approximate because speaker groups are indivisible; actual budgets are plotted.",
                                "BADGE uses fixed 128-d random projection and at most 100 k-means++ centers per acquisition."]}
            if detector_method == "D27":
                result.update(detector_method="D27", feature_audit=feature_audit,
                    training_candidate_digest=digest([r["id"] for r in train]),
                    decision_unit="Original clip prediction; whole-speaker label queries with all retained audio charged")
                result["notes"] += [
                    "D27 fits three independently scaled balanced C1 linear heads; acquisition uses their actual equal probability vote.",
                    "Distance/BADGE geometry uses a separately train-fitted concatenated scaler; BADGE is an ensemble-posterior proxy, not an exact multi-head gradient.",
                    "Committee is disagreement among the actual three encoder heads, unlike the legacy regularization committee.",
                    "All feature extraction paths were denied; immutable cached reads bypass the model lock only inside those denial guards."]
            destination = output_root / f"{strategy}-s{seed}-{run_stamp}.json"
            try:
                for round_no in range(5):
                    if detector_method is None:
                        scaler, model = _fit(X[selected], oracle[selected], seed)
                        probabilities = model.predict_proba(scaler.transform(E))
                    else:
                        from .active_fusion import fit_d27
                        scaler, model = fit_d27(X[selected], oracle[selected], len(labels), seed)
                        probabilities = model.predict_proba(E)
                    result["rounds"].append({"round": round_no, "labeled_seconds": float(durations[selected].sum()),
                                             "labeled_clips": len(selected), "labeled_speakers": len({train[i]["speaker_id"] for i in selected}),
                                             "metrics": detection_metrics(truth, probabilities, [r["speaker_id"] for r in dev], labels),
                                             "elapsed_seconds": time.monotonic() - started})
                    if detector_method == "D27":
                        result["rounds"][-1]["revealed_training_digest"] = digest([train[i]["id"] for i in selected])
                    write_json(destination, result)
                    if round_no == 4:
                        break
                    pool = np.asarray([i for i in range(len(train)) if i not in selected])
                    transformed = scaler.transform(X)
                    if detector_method is None:
                        probability = model.predict_proba(transformed[pool])
                        order = _score_order(strategy, transformed, selected, pool, oracle[selected], probability, rng, seed)
                    else:
                        from .active_fusion import component_probabilities
                        probability = model.predict_proba(X[pool])
                        committee = component_probabilities(model, X[pool]) if strategy == "committee" else None
                        order = _score_order(strategy, transformed, selected, pool, oracle[selected], probability, rng, seed,
                                             committee_probabilities=committee)
                    target = (.2 + .1 * round_no) * total_seconds
                    new = _duration_batch(order, pool, metadata, max(0, target - durations[selected].sum()))
                    selected.extend(new)
                xx = [r["labeled_seconds"] / total_seconds for r in result["rounds"]]
                yy = [r["metrics"]["speaker_balanced_macro_f1"] for r in result["rounds"]]
                if xx[-1] <= xx[0]:
                    raise ValueError("No acquisition group fits the requested label budget")
                result["area_under_learning_curve"] = float(trapezoid(yy, xx) / (xx[-1] - xx[0]))
                result["status"] = "completed"
            except Exception as exc:
                result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            result["wall_seconds"] = time.monotonic() - started
            write_json(destination, result)
            print(f"{strategy} seed {seed}: {result['status']}", flush=True)
