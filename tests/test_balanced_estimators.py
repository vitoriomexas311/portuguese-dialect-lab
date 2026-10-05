"""Train-only speaker mass, context integrity, and fixed fusion probability order."""
import unittest
from unittest.mock import patch
import numpy as np

from ptdialect.balanced_estimators import SpeakerBalancedFusion, speaker_balanced_weights
from ptdialect.estimators import MethodBlocked
from ptdialect.methods import make_estimator


class SpeakerBalancedTests(unittest.TestCase):
    def test_duplicate_clip_preserves_group_relative_mass(self):
        y = np.array([0, 0, 0, 1, 1, 1, 1])
        groups = np.array(["a", "a", "b", "c", "d", "d", "d"])
        w, audit = speaker_balanced_weights(y, groups, 2)
        y2, groups2 = np.r_[y, y[0]], np.concatenate([groups, groups[:1]])
        w2, _ = speaker_balanced_weights(y2, groups2, 2)
        for g in set(groups):
            self.assertAlmostEqual(w[groups == g].sum() / w.sum(),
                                   w2[groups2 == g].sum() / w2.sum())
            self.assertAlmostEqual(w[groups == g].sum() / w.sum(), .25)
        self.assertAlmostEqual(w.sum(), len(y))
        self.assertAlmostEqual(w2.sum(), len(y2))
        self.assertAlmostEqual(audit["per_class"]["0"]["total_mass"], len(y) / 2)
        self.assertEqual(set(audit["per_class"]), {"0", "1"})

    def test_group_label_inconsistency_and_missing_group_block(self):
        with self.assertRaisesRegex(MethodBlocked, "inconsistent"):
            speaker_balanced_weights(np.array([0, 1]), ["same", "same"], 2)
        with self.assertRaisesRegex(MethodBlocked, "speaker IDs"):
            speaker_balanced_weights(np.array([0, 1]), ["", "a"], 2)
        for labels in (np.array([0., 1.]), np.array([0, 0]), np.array([[0], [1]])):
            with self.assertRaises(MethodBlocked):
                speaker_balanced_weights(labels, ["a", "b"], 2)

    @staticmethod
    def fixture():
        y = np.array([0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2])
        groups = ["a", "a", "b", "c", "c", "c", "d", "d", "e", "f", "f", "f"]
        records = [dict(id=f"clip-{i}", speaker_id=g, label=f"label-{k}")
                   for i, (g, k) in enumerate(zip(groups, y))]
        X = np.random.default_rng(42).normal(size=(len(y), 5120)).astype(np.float32)
        return X, y, records

    def test_missing_and_reordered_context_block(self):
        X, y, records = self.fixture()
        with self.assertRaisesRegex(MethodBlocked, "matching training context"):
            SpeakerBalancedFusion(3).fit(X, y)
        for mutation in ("missing", "swapped", "short", "duplicate_id", "wrong_rows"):
            context = [dict(r) for r in records]
            values = X
            if mutation == "missing":
                del context[0]["speaker_id"]
            elif mutation == "swapped":
                context[0], context[-1] = context[-1], context[0]
            elif mutation == "short":
                context.pop()
            elif mutation == "duplicate_id":
                context[0]["id"] = context[1]["id"]
            else:
                values = X[:-1]
            with self.subTest(mutation=mutation), self.assertRaises(MethodBlocked):
                SpeakerBalancedFusion(3).fit_context(context).fit(values, y)

    def test_weighted_train_scaling_and_fixed_probability_columns(self):
        X, y, records = self.fixture()
        weights, _ = speaker_balanced_weights(y, [r["speaker_id"] for r in records], 3)
        estimator = make_estimator("D36", 3, 42).fit_context(records).fit(X, y)
        np.testing.assert_allclose(estimator.scalers_[0].mean_, np.average(X[:, :2048], axis=0, weights=weights), atol=5e-8)
        self.assertFalse(hasattr(estimator, "training_context_"))
        self.assertTrue(all(m.class_weight is None for m in estimator.models_))
        p = estimator.predict_proba(X[:4])
        np.testing.assert_array_equal(estimator.classes_, [0, 1, 2])
        np.testing.assert_allclose(p.sum(axis=1), 1)
        self.assertEqual(p.shape, (4, 3))
        self.assertTrue(np.isfinite(p).all())
        # Exercise actual class-column realignment, independently of sklearn's
        # usual sorted ordering; each fake branch deliberately emits [2,0,1].
        class ReversedHead:
            classes_ = np.array([2, 0, 1])
            def predict_proba(self, values):
                return np.tile([.6, .1, .3], (len(values), 1))
        with patch.object(estimator, "models_", [ReversedHead() for _ in range(3)]):
            np.testing.assert_allclose(estimator.predict_proba(X[:2]), [[.1, .3, .6]] * 2)
        means = [s.mean_.copy() for s in estimator.scalers_]
        estimator.predict_proba(X[:2] + 100)
        for scaler, mean in zip(estimator.scalers_, means):
            np.testing.assert_array_equal(scaler.mean_, mean)
        self.assertEqual(sum(c["groups"] for c in estimator.training_weight_audit_["per_class"].values()), 6)

    def test_bad_features_block_before_fit(self):
        X, y, records = self.fixture()
        for bad in (X[:, :-1], np.full_like(X, np.nan), X[:, 0]):
            with self.assertRaisesRegex(MethodBlocked, "block widths"):
                SpeakerBalancedFusion(3).fit_context(records).fit(bad, y)


if __name__ == "__main__":
    unittest.main()
