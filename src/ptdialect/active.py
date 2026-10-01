"""Retrospective label-reveal experiments with matched duration budgets."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from scipy.special import xlogy
from sklearn.cluster import kmeans_plusplus
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .benchmark import balanced_subset, summary, validate_isolation
from .features import build_features
from .io import digest, read_jsonl, revision, utcnow, write_json
from .metrics import detection_metrics
from .runner import inference_records

STRATEGIES = ("random", "entropy", "margin", "coreset", "committee", "badge")


def _fit(X, y, seed):
    scaler = StandardScaler().fit(X)
    model = LogisticRegression(C=1, max_iter=1000, class_weight="balanced", random_state=seed).fit(scaler.transform(X), y)
    return scaler, model


def _score_order(strategy, X, labeled, pool, y_revealed, probabilities, rng, seed):
    """Only revealed labels enter this selector; no oracle or evaluation labels."""
    if strategy == "random":
        return rng.permutation(len(pool))
    if strategy == "entropy":
        scores = -xlogy(probabilities, probabilities).sum(axis=1)
    elif strategy == "margin":
        top = np.sort(probabilities, axis=1)[:, -2:]
        scores = -(top[:, 1] - top[:, 0])
    elif strategy == "coreset":
        distances = ((X[pool, None, :] - X[np.asarray(labeled)[None, :], :]) ** 2).sum(axis=-1).min(axis=1)
        # Greedy farthest-first ordering recalculates coverage after each choice.
        order, available = [], np.ones(len(pool), dtype=bool)
        for _ in pool:
            i = int(np.argmax(np.where(available, distances, -np.inf)))
            order.append(i); available[i] = False
            distances = np.minimum(distances, ((X[pool] - X[pool[i]]) ** 2).sum(axis=1))
        return np.asarray(order)
    elif strategy == "committee":
        predictions = []
        for member in range(3):
            model = LogisticRegression(C=(.1, 1, 10)[member], max_iter=1000, class_weight="balanced", random_state=seed + member)
            model.fit(X[labeled], y_revealed)
            predictions.append(model.predict_proba(X[pool]))
        pp = np.asarray(predictions)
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
    chosen, total = [], 0.0
    speaker_counts = {}
    # Raise per-speaker cap only when necessary; identical rule for every strategy.
    for cap in (1, 2, 4, 8, 100000):
        for offset in order:
            idx = pool[int(offset)]
            if idx in chosen:
                continue
            r = records[idx]
            if speaker_counts.get(r["speaker_id"], 0) >= cap:
                continue
            duration = min(float(r["duration"]), 10)
            if total + duration <= seconds + 1e-8:
                chosen.append(idx); total += duration
                speaker_counts[r["speaker_id"]] = speaker_counts.get(r["speaker_id"], 0) + 1
        if seconds - total < 3:
            break
    return chosen


def simulate(manifest, feature="xlsr_mean", train_limit=150, eval_limit=50, seeds=(17, 42, 73)):
    rows = read_jsonl(manifest)
    validate_isolation(rows)
    labels = sorted(k for k, v in summary(rows).items() if v["primary_eligible"])
    if len(labels) < 2:
        raise ValueError("Two primary-eligible labels required")
    train = balanced_subset([r for r in rows if r["split"] == "train" and r["label"] in labels], train_limit)
    dev = balanced_subset([r for r in rows if r["split"] == "dev" and r["label"] in labels], eval_limit)
    matrix, _ = build_features(inference_records(train + dev), feature, Path(".artifacts/features"))
    X, E = matrix[:len(train)], matrix[len(train):]
    label_map = {name: i for i, name in enumerate(labels)}
    # The oracle exists only in the simulation runner, not in acquisition functions.
    oracle = np.asarray([label_map[r["label"]] for r in train])
    truth = np.asarray([label_map[r["label"]] for r in dev])
    durations = np.asarray([min(float(r["duration"]), 10) for r in train])
    total_seconds = durations.sum()
    for seed in seeds:
        rng = np.random.default_rng(seed)
        # Explicit oracle-assisted balanced initial seed; all strategies receive the same set.
        initial = [int(rng.choice(np.where(oracle == c)[0])) for c in range(len(labels))]
        remaining = np.asarray([i for i in range(len(train)) if i not in initial])
        initial.extend(_duration_batch(rng.permutation(len(remaining)), remaining, train, max(0, .1 * total_seconds - durations[initial].sum())))
        for strategy in STRATEGIES:
            started = time.monotonic()
            rng = np.random.default_rng(seed)
            selected = list(initial)
            result = {"strategy": strategy, "seed": seed, "code_commit": revision(), "feature": feature,
                      "created_at": utcnow(), "simulation": True, "status": "running", "labels": labels,
                      "initial_seed_digest": digest(sorted(train[i]["id"] for i in initial)),
                      "evaluation_digest": digest([r["id"] for r in dev]), "pool_seconds": float(total_seconds), "rounds": [],
                      "notes": ["Existing verified corpus labels revealed only after selection.",
                                "Initial seed deliberately contains each class; this uses an oracle-assisted research setup.",
                                "BADGE uses fixed 128-d random projection and at most 100 k-means++ centers per acquisition."]}
            destination = Path("results/active") / f"{strategy}-s{seed}.json"
            try:
                for round_no in range(5):
                    scaler, model = _fit(X[selected], oracle[selected], seed)
                    probabilities = model.predict_proba(scaler.transform(E))
                    result["rounds"].append({"round": round_no, "labeled_seconds": float(durations[selected].sum()),
                                             "labeled_clips": len(selected), "labeled_speakers": len({train[i]["speaker_id"] for i in selected}),
                                             "metrics": detection_metrics(truth, probabilities, [r["speaker_id"] for r in dev], labels),
                                             "elapsed_seconds": time.monotonic() - started})
                    write_json(destination, result)
                    if round_no == 4:
                        break
                    pool = np.asarray([i for i in range(len(train)) if i not in selected])
                    transformed = scaler.transform(X)
                    probability = model.predict_proba(transformed[pool])
                    order = _score_order(strategy, transformed, selected, pool, oracle[selected], probability, rng, seed)
                    target = (.2 + .1 * round_no) * total_seconds
                    new = _duration_batch(order, pool, train, max(0, target - durations[selected].sum()))
                    selected.extend(new)
                xx = [r["labeled_seconds"] / total_seconds for r in result["rounds"]]
                yy = [r["metrics"]["speaker_balanced_macro_f1"] for r in result["rounds"]]
                result["area_under_learning_curve"] = float(np.trapezoid(yy, xx) / (xx[-1] - xx[0]))
                result["status"] = "completed"
            except Exception as exc:
                result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            result["wall_seconds"] = time.monotonic() - started
            write_json(destination, result)
            print(f"{strategy} seed {seed}: {result['status']}", flush=True)
