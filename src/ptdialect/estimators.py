"""Small, auditable detector heads and explicit context requirements."""
from __future__ import annotations

import numpy as np
from scipy.special import softmax
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.svm import SVC
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import MiniBatchKMeans
from sklearn.semi_supervised import LabelSpreading
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch import nn


class _ReverseGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, strength):
        ctx.strength = strength
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.strength * grad, None


def reverse_gradient(x, strength):
    return _ReverseGradient.apply(x, strength)


class SmallHead(nn.Module):
    """Serializable small neural architectures over cached frozen features."""
    def __init__(self, width, n_classes, mode, n_domains=0):
        super().__init__()
        self.mode = mode
        if mode == "D05":
            if width != 8192:
                raise MethodBlocked("blocked_dependency: CNN requires 64x128 mel features")
            self.encoder = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((2, 4)), nn.Flatten())
            output = 256
        elif mode == "D06":
            if width != 8192:
                raise MethodBlocked("blocked_dependency: TDNN requires 64x128 mel features")
            self.encoder = nn.Sequential(nn.Conv1d(64, 48, 5, padding=2), nn.ReLU(), nn.Conv1d(48, 64, 3, dilation=2, padding=2), nn.ReLU())
            output = 128
        elif mode == "D13":
            if width != 4096:
                raise MethodBlocked("blocked_dependency: layer mixing requires 4x1024 layer means")
            self.layer_logits = nn.Parameter(torch.zeros(4))
            output = 1024
        elif mode == "D14":
            if width != 32768:
                raise MethodBlocked("blocked_dependency: attention requires 32x1024 temporal bins")
            self.encoder = nn.Sequential(nn.Linear(1024, 64), nn.Tanh())
            self.attention = nn.Linear(64, 1)
            output = 64
        else:
            self.encoder = nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Dropout(.1), nn.Linear(128, 64), nn.ReLU())
            output = 64
        self.classifier = nn.Linear(output, n_classes)
        if n_domains:
            self.domain = nn.Linear(output, n_domains)

    def forward(self, X, return_embedding=False):
        if self.mode == "D05":
            z = self.encoder(X.reshape(-1, 1, 64, 128))
        elif self.mode == "D06":
            h = self.encoder(X.reshape(-1, 64, 128))
            z = torch.cat([h.mean(dim=2), h.std(dim=2, unbiased=False)], dim=1)
        elif self.mode == "D13":
            z = (X.reshape(-1, 4, 1024) * torch.softmax(self.layer_logits, dim=0)[None, :, None]).sum(dim=1)
        elif self.mode == "D14":
            h = self.encoder(X.reshape(-1, 32, 1024))
            z = (h * torch.softmax(self.attention(h), dim=1)).sum(dim=1)
        else:
            z = self.encoder(X)
        logits = self.classifier(z)
        return (logits, z) if return_embedding else logits


class MethodBlocked(ValueError):
    """A preregistered method cannot run without its required inputs."""


class Head(ClassifierMixin, BaseEstimator):
    def __init__(self, n_classes, seed=17):
        self.n_classes, self.seed = n_classes, seed

    def _y(self, y):
        y = np.asarray(y, dtype=int)
        if set(y) != set(range(self.n_classes)):
            raise MethodBlocked("blocked_data: every declared class must occur in training")
        self.classes_ = np.arange(self.n_classes)
        return y

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def fit_context(self, records):
        self.records_ = list(records)
        return self

    def set_unlabeled(self, X):
        self.unlabeled_ = np.asarray(X)
        return self

    def set_augmented_features(self, X):
        self.augmented_ = np.asarray(X)
        return self

    def _sources(self, n):
        records = getattr(self, "records_", [])
        if len(records) != n:
            raise MethodBlocked("blocked_data: call fit_context with matching training records")
        values = [r.get("source") or r.get("dataset") for r in records]
        if any(not x for x in values):
            raise MethodBlocked("blocked_data: missing training source metadata")
        _, groups = np.unique(values, return_inverse=True)
        return groups


class EstimatorAdapter(Head):
    def __init__(self, n_classes, seed=17, kind="logistic", C=None):
        super().__init__(n_classes, seed)
        self.kind = kind
        self.C = C

    def fit(self, X, y):
        y = self._y(y)
        if self.C is not None and (self.kind not in {"logistic", "svm"} or
                                   isinstance(self.C, (bool, np.bool_)) or
                                   not isinstance(self.C, (int, float, np.integer, np.floating)) or
                                   not np.isfinite(self.C) or self.C <= 0):
            raise ValueError("C override requires a finite positive scalar and logistic/SVM adapter")
        self.scaler_ = StandardScaler()
        Z = self.scaler_.fit_transform(np.asarray(X, dtype=np.float32))
        models = {
            "logistic": lambda: LogisticRegression(C=1 if self.C is None else self.C, class_weight="balanced", max_iter=400, random_state=self.seed),
            "svm": lambda: SVC(C=3 if self.C is None else self.C, kernel="rbf", probability=True, class_weight="balanced", random_state=self.seed),
            "boost": lambda: HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, l2_regularization=1, random_state=self.seed),
            "forest": lambda: RandomForestClassifier(n_estimators=160, max_features="sqrt", min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=1, random_state=self.seed),
            "lda": lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        }
        self.model_ = models[self.kind]().fit(Z, y)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(self.scaler_.transform(np.asarray(X, dtype=np.float32)))


class AcousticMixture(Head):
    def fit(self, X, y):
        y = self._y(y)
        self.scaler_ = StandardScaler().fit(X)
        Z = self.scaler_.transform(X)
        self.models_ = [GaussianMixture(n_components=min(3, max(1, int(sum(y == k)) // 5)), covariance_type="diag", reg_covar=.05, max_iter=150, random_state=self.seed).fit(Z[y == k]) for k in self.classes_]
        return self

    def predict_proba(self, X):
        Z = self.scaler_.transform(X)
        return softmax(np.column_stack([m.score_samples(Z) for m in self.models_]), axis=1)


class PrototypeClassifier(Head):
    def fit(self, X, y):
        y = self._y(y)
        self.scaler_ = StandardScaler().fit(X)
        Z = normalize(self.scaler_.transform(X))
        self.centroids_ = normalize(np.array([Z[y == k].mean(axis=0) for k in self.classes_]))
        return self

    def predict_proba(self, X):
        return softmax(10 * normalize(self.scaler_.transform(X)) @ self.centroids_.T, axis=1)


class TextClassifier(Head):
    def __init__(self, n_classes, seed=17, kind="char"):
        super().__init__(n_classes, seed)
        self.kind = kind

    def fit(self, X, y):
        y = self._y(y)
        if self.kind == "char":
            self.vectorizer_ = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), max_features=30000, sublinear_tf=True)
        elif self.kind == "phone":
            # IPA stress/combining diacritics are meaningful token content.
            # Word-boundary regexes can silently erase them.
            self.vectorizer_ = TfidfVectorizer(analyzer="word", tokenizer=str.split, token_pattern=None,
                                             lowercase=False, ngram_range=(1, 3), max_features=30000, sublinear_tf=True)
        else:
            self.vectorizer_ = TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\b\S+\b", ngram_range=(1, 2), max_features=30000, sublinear_tf=True)
        Z = self.vectorizer_.fit_transform(np.asarray(X, dtype=str).ravel())
        self.model_ = LogisticRegression(C=2, class_weight="balanced", max_iter=400, random_state=self.seed).fit(Z, y)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(self.vectorizer_.transform(np.asarray(X, dtype=str).ravel()))


class UnitClassifier(Head):
    def _frames(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != 32 * 1024:
            raise MethodBlocked("blocked_dependency: unit model needs 32 x 1024 XLS-R temporal bins")
        return X.reshape(-1, 32, 1024)

    def _strings(self, X):
        frames = self._frames(X)
        units = self.quantizer_.predict(frames.reshape(-1, 1024)).reshape(len(frames), 32)
        return np.array([" ".join(f"u{i}" for i in row) for row in units])

    def fit(self, X, y):
        self._y(y)
        frames = self._frames(X).reshape(-1, 1024)
        rng = np.random.default_rng(self.seed)
        frames = frames[rng.choice(len(frames), min(16000, len(frames)), replace=False)]
        self.quantizer_ = MiniBatchKMeans(n_clusters=min(64, len(frames)), batch_size=256, n_init=3, random_state=self.seed).fit(frames)
        self.text_ = TextClassifier(self.n_classes, self.seed, "phone").fit(self._strings(X), y)
        return self

    def predict_proba(self, X):
        return self.text_.predict_proba(self._strings(X))


class AlignedLogistic(Head):
    """Train-source whitening; unseen input uses pooled training whitening."""
    def fit(self, X, y):
        y = self._y(y)
        groups = self._sources(len(y))
        if len(set(groups)) < 2:
            raise MethodBlocked("blocked_data: covariance alignment needs multiple training sources")
        # A bounded shared PCA subspace makes covariance estimation stable and cheap.
        from sklearn.decomposition import PCA
        self.scaler_ = StandardScaler().fit(X)
        self.pca_ = PCA(n_components=min(64, len(y) - 2, np.shape(X)[1]), random_state=self.seed).fit(self.scaler_.transform(X))
        Z = self.pca_.transform(self.scaler_.transform(X))
        self.mean_ = Z.mean(axis=0)
        self.whitener_ = self._white(Z)
        aligned = np.zeros_like(Z)
        for g in np.unique(groups):
            mask = groups == g
            if mask.sum() < 3:
                raise MethodBlocked("blocked_data: each source requires at least three training clips")
            aligned[mask] = (Z[mask] - Z[mask].mean(axis=0)) @ self._white(Z[mask])
        self.model_ = LogisticRegression(class_weight="balanced", max_iter=400, random_state=self.seed).fit(aligned, y)
        return self

    @staticmethod
    def _white(Z):
        cov = np.atleast_2d(np.cov(Z, rowvar=False))
        vals, vecs = np.linalg.eigh(cov + np.eye(cov.shape[0]) * .1)
        return (vecs * (1 / np.sqrt(vals))) @ vecs.T

    def predict_proba(self, X):
        Z = self.pca_.transform(self.scaler_.transform(X))
        return self.model_.predict_proba((Z - self.mean_) @ self.whitener_)


class HierarchicalClassifier(Head):
    def fit(self, X, y):
        y = self._y(y)
        records = getattr(self, "records_", [])
        parents = [r.get("parent_label") or r.get("country") for r in records]
        if len(parents) != len(y) or any(not x for x in parents):
            raise MethodBlocked("blocked_data: hierarchical model requires explicit parent_label/country metadata")
        self.parent_names_, py = np.unique(parents, return_inverse=True)
        mapping = {}
        for k in self.classes_:
            candidates = np.unique(py[y == k])
            if len(candidates) != 1:
                raise MethodBlocked("blocked_data: regional label has inconsistent parent")
            mapping[k] = int(candidates[0])
        if len(self.parent_names_) < 2 or not any(sum(v == p for v in mapping.values()) > 1 for p in np.unique(py)):
            raise MethodBlocked("blocked_data: hierarchy requires multiple parents and a parent with multiple child labels")
        self.scaler_ = StandardScaler().fit(X)
        Z = self.scaler_.transform(X)
        self.parent_ = LogisticRegression(class_weight="balanced", max_iter=400, random_state=self.seed).fit(Z, py)
        self.children_ = {}
        for p in np.unique(py):
            labels = np.array([k for k, v in mapping.items() if v == p])
            mask = py == p
            model = None if len(labels) == 1 else LogisticRegression(class_weight="balanced", max_iter=400, random_state=self.seed).fit(Z[mask], y[mask])
            self.children_[p] = (labels, model)
        return self

    def predict_proba(self, X):
        Z = self.scaler_.transform(X)
        parents = self.parent_.predict_proba(Z)
        result = np.zeros((len(Z), self.n_classes))
        for p, (labels, model) in self.children_.items():
            conditional = np.ones((len(Z), 1)) if model is None else model.predict_proba(Z)
            result[:, labels] = parents[:, p, None] * conditional
        return result


class SemiSupervised(Head):
    def __init__(self, n_classes, seed=17, mode="D28"):
        super().__init__(n_classes, seed)
        self.mode = mode

    def fit(self, X, y):
        y = self._y(y)
        U = getattr(self, "unlabeled_", None)
        if U is None or not len(U):
            raise MethodBlocked("blocked_data: supply unlabeled training-pool features using set_unlabeled")
        self.scaler_ = StandardScaler().fit(X)
        Z, V = self.scaler_.transform(X), self.scaler_.transform(U)
        if self.mode == "D28":
            if len(Z) + len(V) > 6000:
                raise MethodBlocked("blocked_data: graph budget is limited to 6000 training examples")
            # gamma scaled by feature dimension; graph includes train only.
            self.model_ = LabelSpreading(kernel="rbf", gamma=1 / Z.shape[1], alpha=.2, max_iter=60).fit(np.vstack([Z, V]), np.r_[y, np.full(len(V), -1)])
            self.pseudo_count_ = len(V)
        else:
            self.model_ = LogisticRegression(C=1, class_weight="balanced", max_iter=400, random_state=self.seed).fit(Z, y)
            remaining = np.ones(len(V), dtype=bool)
            train_X, train_y = Z.copy(), y.copy()
            self.pseudo_count_ = 0
            for _ in range(3):
                ix = np.flatnonzero(remaining)
                if not len(ix):
                    break
                probs = self.model_.predict_proba(V[ix])
                chosen = probs.max(axis=1) >= .90
                if not chosen.any():
                    break
                train_X = np.vstack([train_X, V[ix[chosen]]])
                train_y = np.r_[train_y, probs[chosen].argmax(axis=1)]
                remaining[ix[chosen]] = False
                self.pseudo_count_ += int(chosen.sum())
                self.model_.fit(train_X, train_y)
        return self

    def predict_proba(self, X):
        p = self.model_.predict_proba(self.scaler_.transform(X))
        return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)


class FeatureFusion(Head):
    def __init__(self, n_classes, seed=17, mode="D26", C=None):
        super().__init__(n_classes, seed)
        self.mode = mode
        self.C = C

    def _blocks(self, X):
        from .features import FEATURE_BLOCKS
        name = "multi_encoder"
        widths = FEATURE_BLOCKS[name]
        if sum(widths) != np.shape(X)[1]:
            raise MethodBlocked(f"blocked_dependency: {name} block widths do not match features")
        return np.split(np.asarray(X, dtype=np.float32), np.cumsum(widths)[:-1], axis=1)

    def fit(self, X, y):
        y = self._y(y)
        if self.C is not None and (self.mode != "D27" or isinstance(self.C, (bool, np.bool_))
                                  or not isinstance(self.C, (int, float, np.integer, np.floating))
                                  or not np.isfinite(self.C) or self.C <= 0):
            raise ValueError("A fusion C override must be finite, positive and restricted to D27")
        if self.mode == "D25":
            X = np.asarray(X, dtype=object)
            self.scaler_ = StandardScaler().fit(np.asarray(X[:, :-1], dtype=float))
            self.vectorizer_ = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), max_features=20000, sublinear_tf=True)
            Z = sparse.hstack([sparse.csr_matrix(self.scaler_.transform(np.asarray(X[:, :-1], dtype=float))), self.vectorizer_.fit_transform(X[:, -1].astype(str))]).tocsr()
            self.model_ = LogisticRegression(C=1, class_weight="balanced", max_iter=400, random_state=self.seed).fit(Z, y)
        elif self.mode == "D26":
            X = np.asarray(X, dtype=object)
            self.models_ = [EstimatorAdapter(self.n_classes, self.seed).fit(np.asarray(X[:, :-1], dtype=float), y), TextClassifier(self.n_classes, self.seed, "char").fit(X[:, -1], y)]
        else:
            self.models_ = [EstimatorAdapter(self.n_classes, self.seed, C=self.C).fit(block, y) for block in self._blocks(X)]
        return self

    def predict_proba(self, X):
        if self.mode == "D25":
            X = np.asarray(X, dtype=object)
            Z = sparse.hstack([sparse.csr_matrix(self.scaler_.transform(np.asarray(X[:, :-1], dtype=float))), self.vectorizer_.transform(X[:, -1].astype(str))]).tocsr()
            return self.model_.predict_proba(Z)
        if self.mode == "D26":
            X = np.asarray(X, dtype=object)
            return .5 * (self.models_[0].predict_proba(np.asarray(X[:, :-1], dtype=float)) + self.models_[1].predict_proba(X[:, -1]))
        return np.mean([model.predict_proba(block) for model, block in zip(self.models_, self._blocks(X))], axis=0)


class GroupedStacking(Head):
    """Learn encoder fusion from speaker-disjoint out-of-fold train predictions."""
    def _blocks(self, X):
        from .features import FEATURE_BLOCKS
        X = np.asarray(X, dtype=np.float32)
        widths = FEATURE_BLOCKS["multi_encoder"]
        if X.ndim != 2 or X.shape[1] != sum(widths):
            raise MethodBlocked("blocked_dependency: stacking requires declared multi_encoder block widths")
        return np.split(X, np.cumsum(widths)[:-1], axis=1)

    def fit(self, X, y):
        import hashlib
        import json
        y = self._y(y)
        records = getattr(self, "records_", [])
        if len(records) != len(y) or any(not r.get("speaker_id") for r in records):
            raise MethodBlocked("blocked_data: stacking requires matching training speaker IDs via fit_context")
        groups = np.asarray([str(r["speaker_id"]) for r in records])
        for speaker in np.unique(groups):
            if len(np.unique(y[groups == speaker])) != 1:
                raise MethodBlocked("blocked_data: a training speaker has inconsistent class labels")
        counts = {int(k): len(set(groups[y == k])) for k in self.classes_}
        if min(counts.values()) < 3:
            raise MethodBlocked("blocked_data: stacking needs at least three independent training speakers per class")
        blocks = self._blocks(X)
        oof = np.full((len(y), len(blocks) * self.n_classes), np.nan)
        assigned = np.zeros(len(y), dtype=int)
        splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=self.seed)
        self.fold_metadata_ = []
        for fold, (train_idx, holdout_idx) in enumerate(splitter.split(np.zeros(len(y)), y, groups)):
            train_groups, holdout_groups = set(groups[train_idx]), set(groups[holdout_idx])
            if train_groups & holdout_groups:
                raise MethodBlocked("blocked_data: stacking group isolation failed")
            if set(y[train_idx]) != set(self.classes_):
                raise MethodBlocked("blocked_data: a grouped stacking training fold is missing a class")
            for encoder, block in enumerate(blocks):
                base = EstimatorAdapter(self.n_classes, self.seed, "logistic").fit(block[train_idx], y[train_idx])
                oof[holdout_idx, encoder * self.n_classes:(encoder + 1) * self.n_classes] = base.predict_proba(block[holdout_idx])
            assigned[holdout_idx] += 1
            def group_digest(values):
                return hashlib.sha256(json.dumps(sorted(values)).encode()).hexdigest()
            self.fold_metadata_.append({"fold": fold, "training_clips": len(train_idx), "holdout_clips": len(holdout_idx),
                                        "training_speakers": len(train_groups), "holdout_speakers": len(holdout_groups),
                                        "training_speaker_digest": group_digest(train_groups),
                                        "holdout_speaker_digest": group_digest(holdout_groups),
                                        "speaker_overlap": False})
        if not np.isfinite(oof).all() or not np.all(assigned == 1):
            raise MethodBlocked("blocked_data: stacking out-of-fold rows are incomplete or duplicated")
        self.meta_model_ = LogisticRegression(C=1, class_weight="balanced", max_iter=400, random_state=self.seed).fit(oof, y)
        self.models_ = [EstimatorAdapter(self.n_classes, self.seed, "logistic").fit(block, y) for block in blocks]
        self.stacking_policy_ = "three speaker-grouped training folds; meta classifier sees out-of-fold probabilities only; bases refit full train"
        self.training_speakers_per_class_ = counts
        self.oof_assignments_per_row_ = assigned
        return self

    def predict_proba(self, X):
        probabilities = np.concatenate([model.predict_proba(block) for model, block in zip(self.models_, self._blocks(X))], axis=1)
        return self.meta_model_.predict_proba(probabilities)


class NeuralHead(Head):
    """CPU heads only: full pretrained speech encoders remain frozen."""
    def __init__(self, n_classes, seed=17, mode="D14", epochs=30, batch_size=64):
        super().__init__(n_classes, seed)
        self.mode, self.epochs, self.batch_size = mode, epochs, batch_size

    def fit(self, X, y):
        import torch
        from torch import nn
        y = self._y(y)
        torch.manual_seed(self.seed)
        torch.set_num_threads(2)
        X = np.asarray(X, dtype=np.float32)
        self.scaler_ = StandardScaler().fit(X)
        Z = self.scaler_.transform(X).astype(np.float32)
        domains = None
        if self.mode in {"D18", "D20"}:
            domains = self._sources(len(y))
            if len(set(domains)) < 2:
                raise MethodBlocked("blocked_data: source-aware objective requires multiple sources")
        augmented = None
        if self.mode == "D29":
            augmented = getattr(self, "augmented_", None)
            if augmented is None or augmented.shape != X.shape:
                raise MethodBlocked("blocked_data: paired training-only augmented features required")
            augmented = torch.from_numpy(self.scaler_.transform(augmented).astype(np.float32))
        self.model_ = SmallHead(Z.shape[1], self.n_classes, self.mode, 0 if domains is None else len(set(domains)))
        optim = torch.optim.Adam(self.model_.parameters(), lr=.001, weight_decay=.001)
        weights = torch.tensor(len(y) / (self.n_classes * np.bincount(y)), dtype=torch.float32)
        features, targets = torch.from_numpy(Z), torch.from_numpy(y)
        source_tensor = None if domains is None else torch.tensor(domains, dtype=torch.long)
        groups = None if domains is None else torch.tensor(domains * self.n_classes + y, dtype=torch.long)
        group_weights = None if groups is None else torch.ones(int(groups.max()) + 1)
        rng = np.random.default_rng(self.seed)
        self.loss_history_ = []
        for _ in range(self.epochs):
            self.model_.train()
            losses = []
            for ids in np.array_split(rng.permutation(len(y)), max(1, int(np.ceil(len(y) / self.batch_size)))):
                ix = torch.from_numpy(ids)
                logits, embedding = self.model_(features[ix], return_embedding=True)
                individual = nn.functional.cross_entropy(logits, targets[ix], weight=weights, reduction="none")
                loss = individual.mean()
                if self.mode == "D16":
                    emb = nn.functional.normalize(embedding, dim=1)
                    sim = emb @ emb.T / .2
                    diagonal = torch.eye(len(ix), dtype=torch.bool)
                    same = (targets[ix, None] == targets[ix][None, :]) & ~diagonal
                    valid = same.any(dim=1)
                    if valid.any():
                        logp = nn.functional.log_softmax(sim.masked_fill(diagonal, -1e4), dim=1)
                        contrastive = -(logp * same).sum(dim=1) / same.sum(dim=1).clamp(min=1)
                        loss = loss + .2 * contrastive[valid].mean()
                if self.mode == "D18":
                    domain_logits = self.model_.domain(reverse_gradient(embedding, .1))
                    loss = loss + nn.functional.cross_entropy(domain_logits, source_tensor[ix])
                if self.mode == "D20":
                    present = torch.unique(groups[ix])
                    gl = torch.stack([individual[groups[ix] == g].mean() for g in present])
                    with torch.no_grad():
                        group_weights[present] *= torch.exp(.01 * gl.detach().clamp(max=10))
                        group_weights /= group_weights.sum()
                    selected_weights = group_weights[present]
                    loss = (selected_weights * gl).sum() / selected_weights.sum()
                if self.mode == "D29":
                    aug_logits = self.model_(augmented[ix])
                    p = nn.functional.softmax(logits, dim=1)
                    q = nn.functional.softmax(aug_logits, dim=1)
                    loss = loss + .5 * (p - q).square().sum(dim=1).mean()
                optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model_.parameters(), 5)
                optim.step()
                losses.append(float(loss.detach()))
            self.loss_history_.append(float(np.mean(losses)))
        self.model_.eval()
        return self

    def predict_proba(self, X):
        import torch
        Z = self.scaler_.transform(np.asarray(X, dtype=np.float32)).astype(np.float32)
        self.model_.eval()
        with torch.no_grad():
            values = [torch.softmax(self.model_(torch.from_numpy(Z[i:i + self.batch_size])), dim=1).numpy() for i in range(0, len(Z), self.batch_size)]
        return np.concatenate(values)
