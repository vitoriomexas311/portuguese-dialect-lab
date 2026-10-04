"""Speaker-weighted scores and group-bootstrap intervals."""
from __future__ import annotations

import collections
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score


def speaker_weights(speakers):
    counts = collections.Counter(speakers)
    return np.asarray([1.0 / counts[s] for s in speakers])


def detection_metrics(y, probabilities, speakers, labels):
    y = np.asarray(y, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    k = len(labels)
    if p.shape != (len(y), k) or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Invalid probability matrix")
    if not np.allclose(p.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Probabilities do not sum to one")
    pred = p.argmax(axis=1)
    w = speaker_weights(speakers)
    confidence = p.max(axis=1)
    correct = pred == y
    ece = 0.0
    for lo in np.arange(0, 1, .1):
        mask = (confidence >= lo) & (confidence < lo + .1 if lo < .9 else confidence <= 1)
        if mask.any():
            ece += w[mask].sum() / w.sum() * abs(np.average(correct[mask], weights=w[mask]) - np.average(confidence[mask], weights=w[mask]))
    coverage = []
    for threshold in (0, .5, .6, .7, .8, .9, .95):
        mask = confidence >= threshold
        coverage.append({"threshold": threshold, "coverage": float(w[mask].sum() / w.sum()),
                         "accuracy": float(np.average(correct[mask], weights=w[mask])) if mask.any() else None})
    indices = list(range(k))
    return {
        "speaker_balanced_macro_f1": float(f1_score(y, pred, labels=indices, average="macro", sample_weight=w, zero_division=0)),
        "balanced_accuracy": float(recall_score(y, pred, labels=indices, average="macro", sample_weight=w, zero_division=0)),
        "accuracy": float(accuracy_score(y, pred, sample_weight=w)),
        "per_class_recall": dict(zip(labels, recall_score(y, pred, labels=indices, average=None, sample_weight=w, zero_division=0).tolist())),
        "confusion_matrix": confusion_matrix(y, pred, labels=indices, sample_weight=w).tolist(),
        "ece_10_bins": float(ece),
        "brier": float(np.average(np.sum((p - np.eye(k)[y]) ** 2, axis=1), weights=w)),
        "accuracy_coverage": coverage, "clips": len(y), "speakers": len(set(speakers)),
    }


def _fixed_threshold(threshold):
    if isinstance(threshold, (bool, np.bool_)) or not isinstance(threshold, (int, float, np.integer, np.floating)) or not np.isfinite(threshold) or not 0 <= threshold <= 1.01:
        raise ValueError("Fixed threshold must be a finite number in [0, 1.01]")
    return float(threshold)


def deployed_detection_metrics(y, probabilities, speakers, labels, threshold):
    """All examples count: an abstention is a false negative for its reference.

    Accepted-only accuracy and coverage are explicitly separate from overall
    deployed accuracy/macro-F1. The caller supplies the already fixed policy.
    """
    threshold = _fixed_threshold(threshold)
    y, p = np.asarray(y, dtype=int), np.asarray(probabilities, dtype=float)
    if not len(y) or len(speakers) != len(y) or (y < 0).any() or (y >= len(labels)).any():
        raise ValueError("Matching nonempty references/speakers and supported class indices required")
    # Preserve the existing closed-set probability validation contract.
    detection_metrics(y, p, speakers, labels)
    accepted = p.max(axis=1) >= threshold
    prediction = p.argmax(axis=1)
    prediction[~accepted] = -1
    w = speaker_weights(speakers)
    correct = accepted & (prediction == y)
    indices = list(range(len(labels)))
    matrix = np.zeros((len(labels), len(labels) + 1))
    columns = np.where(accepted, prediction, len(labels))
    np.add.at(matrix, (y, columns), w)
    return {
        "policy": "fixed threshold; abstentions count as errors on all-reference scoring",
        "threshold": threshold, "accept_rule": "maximum class probability >= threshold",
        "speaker_balanced_macro_f1": float(f1_score(y, prediction, labels=indices, average="macro", sample_weight=w, zero_division=0)),
        "balanced_accuracy": float(recall_score(y, prediction, labels=indices, average="macro", sample_weight=w, zero_division=0)),
        "accuracy": float(np.average(correct, weights=w)),
        "per_class_recall": dict(zip(labels, recall_score(y, prediction, labels=indices, average=None, sample_weight=w, zero_division=0).tolist())),
        "coverage": float(w[accepted].sum() / w.sum()),
        "accepted_only_accuracy": float(np.average(correct[accepted], weights=w[accepted])) if accepted.any() else None,
        "accepted_clips": int(accepted.sum()), "abstained_clips": int((~accepted).sum()),
        "accepted_speakers": len(set(np.asarray(speakers)[accepted])),
        "confusion_matrix_with_abstention": matrix.tolist(),
        "confusion_reference_labels": list(labels), "confusion_prediction_labels": [*labels, "__abstain__"],
        "weighting": "original full-evaluation inverse clip count per speaker; restrict only for accepted-only accuracy",
        "clips": len(y), "speakers": len(set(speakers)),
    }


def bootstrap_f1(y, p, speakers, labels, n=1000, seed=42, threshold=None):
    """Stratified speaker bootstrap; repeated clusters get distinct bootstrap IDs."""
    y, p, speakers = np.asarray(y), np.asarray(p), np.asarray(speakers)
    if n < 1:
        raise ValueError("At least one bootstrap resample required")
    prediction = p.argmax(axis=1)
    if threshold is not None:
        threshold = _fixed_threshold(threshold)
        deployed_detection_metrics(y, p, speakers, labels, threshold)
        prediction[p.max(axis=1) < threshold] = -1
    rng = np.random.default_rng(seed)
    strata = collections.defaultdict(list)
    for s in sorted(set(speakers)):
        idx = np.where(speakers == s)[0]
        classes = set(y[idx])
        strata[tuple(sorted(classes))].append(s)
    values = []
    for _ in range(n):
        indices, boot_speakers = [], []
        cluster = 0
        for candidates in strata.values():
            for s in rng.choice(candidates, len(candidates), replace=True):
                idx = np.where(speakers == s)[0]
                indices.extend(idx)
                boot_speakers.extend([str(cluster)] * len(idx))
                cluster += 1
        ix = np.asarray(indices, dtype=int)
        w = speaker_weights(boot_speakers)
        values.append(f1_score(y[ix], prediction[ix], labels=list(range(len(labels))), average="macro", sample_weight=w, zero_division=0))
    return {"low": float(np.quantile(values, .025)), "high": float(np.quantile(values, .975)),
            "resamples": n, "unit": "speaker", "stratified_by_reference_label": True,
            "metric": "closed_set_macro_f1" if threshold is None else "deployed_all_reference_macro_f1",
            "fixed_threshold": threshold, "threshold_refitted_in_resamples": False,
            "repeated_cluster_copies_have_distinct_bootstrap_IDs": True}
