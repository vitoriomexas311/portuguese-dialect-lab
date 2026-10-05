"""Supplemental train-only speaker-balanced fusion of frozen representations."""
from __future__ import annotations

from collections import Counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from .estimators import Head, MethodBlocked


def speaker_balanced_weights(y, groups, n_classes):
    """Return weights summing to N and an aggregate-only audit.

    Before normalization to N, every class has mass 1/K and every group in
    class k has mass 1/(K*G_k). Repeating a row preserves these relative masses,
    not the absolute N-normalized mass or regularized fitted predictions.
    """
    y = np.asarray(y)
    groups = np.asarray(groups, dtype=object)
    if (y.ndim != 1 or groups.ndim != 1 or len(y) != len(groups) or not len(y)
            or n_classes < 2 or not np.issubdtype(y.dtype, np.integer)
            or set(y.tolist()) != set(range(n_classes))):
        raise MethodBlocked("blocked_data: matching integer labels and speaker groups for every class required")
    if any(not isinstance(g, str) or not g.strip() for g in groups):
        raise MethodBlocked("blocked_data: missing training speaker IDs")
    group_labels = {}
    for label, group in zip(y, groups):
        if group in group_labels and group_labels[group] != label:
            raise MethodBlocked("blocked_data: a training speaker has inconsistent class labels")
        group_labels[group] = int(label)
    clips = Counter(groups)
    group_counts = Counter(group_labels.values())
    weights = np.asarray([1.0 / (n_classes * group_counts[int(k)] * clips[g])
                          for k, g in zip(y, groups)], dtype=np.float64)
    weights *= len(y) / weights.sum()
    audit = {
        "policy": "equal_label_then_equal_training_speaker; normalized_to_training_rows",
        "training_rows": len(y), "classes": n_classes,
        "total_mass": float(weights.sum()),
        "weight_min": float(weights.min()), "weight_max": float(weights.max()),
        "per_class": {str(k): {"groups": group_counts[k], "clips": int((y == k).sum()),
                              "total_mass": float(weights[y == k].sum()),
                              "relative_mass": float(weights[y == k].sum() / weights.sum()),
                              "mass_per_group": float(len(y) / (n_classes * group_counts[k]))}
                      for k in range(n_classes)},
    }
    return weights, audit


class SpeakerBalancedFusion(Head):
    """D36: independent weighted scaler/logistic heads, fixed equal fusion."""
    def __init__(self, n_classes, seed=17, C=1.0):
        super().__init__(n_classes, seed)
        self.C = C

    def fit_context(self, records):
        # Do not retain references, geography, source domains or other metadata.
        self.training_context_ = [{key: r.get(key) for key in ("id", "speaker_id", "label")}
                                  for r in records]
        return self

    def _blocks(self, X):
        from .features import FEATURE_BLOCKS
        X = np.asarray(X, dtype=np.float32)
        widths = FEATURE_BLOCKS["multi_encoder"]
        if X.ndim != 2 or X.shape[1] != sum(widths) or not np.isfinite(X).all():
            raise MethodBlocked("blocked_dependency: D36 requires finite declared multi_encoder block widths")
        return np.split(X, np.cumsum(widths)[:-1], axis=1)

    def fit(self, X, y):
        blocks = self._blocks(X)
        y = np.asarray(y)
        records = getattr(self, "training_context_", [])
        if len(records) != len(y) or len(y) != len(blocks[0]):
            raise MethodBlocked("blocked_data: D36 requires matching training context rows via fit_context")
        if any(not isinstance(r[key], str) or not r[key].strip()
               for r in records for key in ("id", "speaker_id", "label")):
            raise MethodBlocked("blocked_data: D36 requires training record IDs, speaker IDs and labels")
        if len({r["id"] for r in records}) != len(records):
            raise MethodBlocked("blocked_data: D36 training record IDs must be unique")
        weights, audit = speaker_balanced_weights(y, [r["speaker_id"] for r in records], self.n_classes)
        labels = sorted({r["label"] for r in records})
        if len(labels) != self.n_classes or any(labels[int(k)] != r["label"] for k, r in zip(y, records)):
            raise MethodBlocked("blocked_data: D36 context labels differ from ordered training targets")
        self.classes_ = np.arange(self.n_classes)
        self.models_, self.scalers_ = [], []
        for block in blocks:
            scaler = StandardScaler().fit(block, sample_weight=weights)
            model = LogisticRegression(C=self.C, class_weight=None, max_iter=400,
                                       random_state=self.seed).fit(scaler.transform(block), y, sample_weight=weights)
            self.scalers_.append(scaler)
            self.models_.append(model)
        audit.update(weighted_training_scaler=True, logistic_class_weight=None,
                     logistic_C=float(self.C), max_iter=400, fusion="fixed_equal_mean_of_three_heads")
        self.training_weight_audit_ = audit
        # Context is unnecessary for prediction/serialization; only aggregates remain.
        del self.training_context_
        return self

    def predict_proba(self, X):
        check_is_fitted(self, ["models_", "scalers_", "classes_"])
        probabilities = []
        for model, scaler, block in zip(self.models_, self.scalers_, self._blocks(X)):
            p = model.predict_proba(scaler.transform(block))
            columns = {int(k): j for j, k in enumerate(model.classes_)}
            if set(columns) != set(self.classes_):
                raise MethodBlocked("blocked_dependency: D36 fitted head lacks a declared probability class")
            probabilities.append(p[:, [columns[int(k)] for k in self.classes_]])
        return np.mean(probabilities, axis=0)
