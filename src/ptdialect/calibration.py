"""Development-only temperature fitting and empirical abstention selection.

Callers must supply an independent calibration development partition. These
functions cannot infer whether an array originated from a held-out test set.
"""
from __future__ import annotations

from collections import Counter
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp


def _finite_scalar(value, name):
    if not np.isscalar(value) or isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite scalar")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite scalar") from exc
    if not np.isfinite(value):
        raise ValueError(f"{name} must be a finite scalar")
    return value


def _probabilities(probabilities):
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 2 or not len(p) or p.shape[1] < 2:
        raise ValueError("Probabilities must be a nonempty rows-by-classes matrix with at least two classes")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Probabilities must be finite and lie in [0, 1]")
    if not np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-6):
        raise ValueError("Each probability row must sum to one")
    return p


def _labeled(probabilities, labels, speaker_ids):
    p = _probabilities(probabilities)
    y = np.asarray(labels)
    if y.ndim != 1 or len(y) != len(p) or y.dtype.kind not in "iu":
        raise ValueError("Labels must be a matching one-dimensional integer array")
    if (y < 0).any() or (y >= p.shape[1]).any():
        raise ValueError("Label index falls outside the probability columns")
    speakers = np.asarray(speaker_ids, dtype=object)
    if speakers.ndim != 1 or len(speakers) != len(p):
        raise ValueError("Speaker IDs must be a matching one-dimensional array")
    if any(s is None or (isinstance(s, str) and not s.strip()) or
           (isinstance(s, (float, np.floating)) and not np.isfinite(s)) for s in speakers):
        raise ValueError("Speaker IDs cannot be missing or empty")
    try:
        counts = Counter(speakers)
    except TypeError as exc:
        raise ValueError("Speaker IDs must be hashable") from exc
    weights = np.asarray([1 / counts[s] for s in speakers], dtype=float)
    return p, y.astype(int), speakers, weights


def apply_temperature(probabilities, T):
    """Rescale probability logits by a positive scalar, preserving zero support.

    Softmax(log(p)/T) equals applying temperature to the underlying logits up
    to their unidentifiable row-wise additive constants. No labels are used.
    """
    p = _probabilities(probabilities)
    T = _finite_scalar(T, "Temperature T")
    if T <= 0:
        raise ValueError("Temperature T must be a finite positive scalar")
    with np.errstate(divide="ignore", over="ignore"):
        log_p = np.log(p)
        z = (log_p - log_p.max(axis=1, keepdims=True)) / T
    return np.exp(z - logsumexp(z, axis=1, keepdims=True))


def _nll(p, y, weights):
    # Exact-zero reference probability has a finite diagnostic floor, and
    # temperature cannot restore support to such a class.
    losses = -np.log(np.maximum(p[np.arange(len(y)), y], 1e-15))
    return float(np.average(losses, weights=weights))


def fit_temperature(prob_dev, y_dev, speaker_ids):
    """Fit T on calibration-dev speakers only; never pass test probabilities.

    The bounded objective is speaker-weighted NLL + 0.001 * log(T)**2.
    Returned metadata is JSON serializable and contains no speaker identities.
    """
    p, y, speakers, weights = _labeled(prob_dev, y_dev, speaker_ids)
    baseline = _nll(p, y, weights)
    regularization = .001

    def objective(log_T):
        return _nll(apply_temperature(p, np.exp(log_T)), y, weights) + regularization * log_T ** 2

    result = minimize_scalar(objective, bounds=(-3, 3), method="bounded", options={"xatol": 1e-5, "maxiter": 200})
    selected = bool(result.success and np.isfinite(result.fun) and result.fun < baseline)
    T = float(np.exp(result.x)) if selected else 1.0
    calibrated = apply_temperature(p, T)
    return {
        "T": T,
        "fit_method": "bounded_scalar_log_temperature_speaker_weighted_nll",
        "log_T_bounds": [-3.0, 3.0],
        "regularization": regularization,
        "regularization_penalty": "regularization * log(T)^2",
        "nll_before": baseline,
        "nll_after": _nll(calibrated, y, weights),
        "fit_success": bool(result.success),
        "used_optimized_temperature": selected,
        "optimizer_message": str(result.message),
        "clips": len(y),
        "speakers": len(set(speakers)),
        "weighting": "one divided by full calibration-partition clip count per speaker",
        "zero_reference_probability_clips": int(np.sum(p[np.arange(len(y)), y] == 0)),
        "nll_probability_floor": 1e-15,
        "partition_requirement": "independent calibration-dev speakers; never test",
        "claim": "empirical development fit; no out-of-sample calibration guarantee",
    }


def choose_abstention_threshold(prob_dev, y_dev, speaker_ids, target_accuracy=.90,
                                min_speakers=5, min_coverage=0.0):
    """Choose maximal empirical dev coverage meeting support and accuracy.

    Ties in confidence are accepted together. Weight each clip by its original
    full-dev speaker weight, then restrict those weights to accepted clips.
    A threshold of 1.01 explicitly abstains on every possible probability row.
    """
    p, y, speakers, weights = _labeled(prob_dev, y_dev, speaker_ids)
    target_accuracy = _finite_scalar(target_accuracy, "target_accuracy")
    min_coverage = _finite_scalar(min_coverage, "min_coverage")
    if not 0 < target_accuracy <= 1:
        raise ValueError("target_accuracy must lie in (0, 1]")
    if not isinstance(min_speakers, (int, np.integer)) or isinstance(min_speakers, bool) or min_speakers < 5:
        raise ValueError("min_speakers must be an integer of at least five")
    if not 0 <= min_coverage <= 1:
        raise ValueError("min_coverage must lie in [0, 1]")
    confidence = p.max(axis=1)
    correct = p.argmax(axis=1) == y
    chosen = None
    # Ascending threshold yields maximum coverage first; include every tie.
    for threshold in np.unique(confidence):
        accepted = confidence >= threshold
        coverage = float(weights[accepted].sum() / weights.sum())
        support = len(set(speakers[accepted]))
        accuracy = float(np.average(correct[accepted], weights=weights[accepted]))
        if support >= min_speakers and coverage >= min_coverage and accuracy >= target_accuracy:
            chosen = dict(threshold=float(threshold), coverage=coverage, empirical_accuracy=accuracy,
                          accepted_speakers=support, accepted_clips=int(accepted.sum()))
            break
    found = chosen is not None
    if not found:
        chosen = dict(threshold=1.01, coverage=0.0, empirical_accuracy=None,
                      accepted_speakers=0, accepted_clips=0)
    return {
        **chosen,
        "target_accuracy": float(target_accuracy),
        "min_speakers": int(min_speakers),
        "min_coverage": float(min_coverage),
        "feasible": found,
        "accept_rule": "maximum calibrated class probability >= threshold",
        "selection_method": "maximum empirical speaker-weighted dev coverage satisfying constraints",
        "accuracy_weighting": "original full-dev per-speaker clip weights restricted to accepted clips",
        "partition_requirement": "independent threshold-selection dev speakers; never test",
        "claim": "empirical development accuracy only; target accuracy is not guaranteed on new speech",
    }
