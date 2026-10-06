"""Adaptive method contracts, especially group-isolated meta training."""
import unittest
from unittest.mock import patch
import numpy as np

from ptdialect.estimators import GroupedStacking, MethodBlocked
from ptdialect.methods import METHODS, PRIMARY_METHOD_IDS, SUPPLEMENTAL_METHOD_IDS, make_estimator


class OnlySpeaker(dict):
    def get(self, key, default=None):
        if key != "speaker_id":
            raise AssertionError(f"Stacking attempted forbidden metadata field {key}")
        return super().get(key, default)


class AdaptiveMethodsTests(unittest.TestCase):
    def test_primary_ids_unchanged_and_followups_explicit(self):
        self.assertEqual(PRIMARY_METHOD_IDS, tuple(f"D{i:02d}" for i in range(1, 31)))
        self.assertEqual(SUPPLEMENTAL_METHOD_IDS, ("D31", "D32", "D33", "D34", "D35", "D36", "D37", "D38"))
        self.assertEqual(METHODS["D32"]["feature"], "wavlm")
        self.assertEqual(METHODS["D33"]["feature"], "wavlm")
        self.assertEqual(METHODS["D34"]["feature"], "multi_encoder")

    def test_lda_and_nonlinear_svm_return_ordered_probabilities(self):
        rng = np.random.default_rng(17)
        y = np.repeat([0, 1, 2], 12)
        X = rng.normal(size=(36, 8)) + y[:, None]
        for mid in ("D32", "D33"):
            with self.subTest(method=mid):
                estimator = make_estimator(mid, 3, 17).fit(X, y)
                p = estimator.predict_proba(X[:4])
                self.assertEqual(p.shape, (4, 3))
                self.assertTrue(np.isfinite(p).all())
                np.testing.assert_allclose(p.sum(axis=1), 1)
                np.testing.assert_array_equal(estimator.classes_, [0, 1, 2])

    def test_stacking_blocks_missing_or_insufficient_speaker_context(self):
        X = np.zeros((12, 5120)); y = np.repeat([0, 1], 6)
        with self.assertRaisesRegex(MethodBlocked, "speaker IDs"):
            GroupedStacking(2).fit(X, y)
        context = [OnlySpeaker(speaker_id=f"class{k}-s{i % 2}") for k in range(2) for i in range(6)]
        with self.assertRaisesRegex(MethodBlocked, "three independent"):
            GroupedStacking(2).fit_context(context).fit(X, y)

    def test_oof_base_predictions_are_speaker_disjoint_and_each_row_once(self):
        from ptdialect.features import FEATURE_BLOCKS
        widths = FEATURE_BLOCKS["multi_encoder"]
        y = np.repeat([0, 1, 2], 12)
        speakers = np.array([f"c{k}-s{i // 3}" for k in range(3) for i in range(12)])
        X = np.zeros((36, sum(widths)), dtype=np.float32)
        for start in np.r_[0, np.cumsum(widths)[:-1]]:
            X[:, start] = np.arange(36)
        seen_holdout_rows = []

        class InstrumentedBase:
            def __init__(self, n_classes, seed=17, kind="logistic"):
                self.n_classes = n_classes

            def fit(self, values, labels):
                self.rows = values[:, 0].astype(int)
                return self

            def predict_proba(self, values):
                query = values[:, 0].astype(int)
                if len(self.rows) < len(X):
                    # This verifies actual fit/predict arguments, not just a
                    # boolean emitted by the implementation under test.
                    assert not (set(speakers[self.rows]) & set(speakers[query]))
                    seen_holdout_rows.extend(query.tolist())
                probability = np.full((len(query), self.n_classes), .1)
                probability[np.arange(len(query)), query % self.n_classes] = .8
                return probability / probability.sum(axis=1, keepdims=True)

        records = [OnlySpeaker(speaker_id=s) for s in speakers]
        with patch("ptdialect.estimators.EstimatorAdapter", InstrumentedBase):
            estimator = GroupedStacking(3, 17).fit_context(records).fit(X, y)
            p = estimator.predict_proba(X[:3])
        # Three independent encoders each predict every training row once OOF.
        np.testing.assert_array_equal(np.bincount(seen_holdout_rows, minlength=36), np.full(36, 3))
        np.testing.assert_array_equal(estimator.oof_assignments_per_row_, np.ones(36))
        self.assertEqual(estimator.meta_model_.n_features_in_, 9)
        self.assertEqual(len(estimator.fold_metadata_), 3)
        self.assertEqual(p.shape, (3, 3))
        np.testing.assert_allclose(p.sum(axis=1), 1)


if __name__ == "__main__":
    unittest.main()
