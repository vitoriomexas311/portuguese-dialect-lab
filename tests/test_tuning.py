"""Training-group tuning and cache-only execution controls."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler as ActualScaler

from ptdialect.estimators import EstimatorAdapter
from ptdialect.tuning import CacheUnavailable, load_cached_features, tune_C


class TuningTests(unittest.TestCase):
    def setUp(self):
        self.y = np.repeat([0, 1], 12)
        self.X = np.column_stack([np.arange(24), np.random.default_rng(17).normal(size=(24, 3))])
        self.records = [{"id": f"row{i}", "speaker_id": f"class{self.y[i]}-s{(i % 12) // 3}"} for i in range(24)]

    def test_C_constructor_clone_and_defaults_preserved(self):
        for kind, default in (("logistic", 1), ("svm", 3)):
            with self.subTest(kind=kind):
                estimator = EstimatorAdapter(2, 17, kind)
                self.assertIsNone(estimator.get_params()["C"])
                self.assertEqual(estimator.fit(self.X, self.y).model_.C, default)
                tuned = clone(estimator).set_params(C=.01).fit(self.X, self.y)
                self.assertEqual(tuned.model_.C, .01)
        with self.assertRaises(ValueError):
            EstimatorAdapter(2, kind="logistic", C=0).fit(self.X, self.y)
        with self.assertRaises(ValueError):
            EstimatorAdapter(2, kind="forest", C=1).fit(self.X, self.y)
        with self.assertRaises(ValueError):
            EstimatorAdapter(2, kind="logistic", C="bad").fit(self.X, self.y)

    def test_each_candidate_fits_scalers_inside_speaker_folds(self):
        fits = []
        class TrackingScaler(ActualScaler):
            def fit(self, values, y=None, sample_weight=None):
                fits.append(values[:, 0].astype(int))
                return super().fit(values, y, sample_weight=sample_weight)
        with patch("ptdialect.estimators.StandardScaler", TrackingScaler):
            result = tune_C(self.X, self.y, self.records, "D09", grid=(.01, 1))
        self.assertEqual(len(fits), 6)
        groups = np.array([r["speaker_id"] for r in self.records])
        for training_ids in fits:
            holdout_ids = np.setdiff1d(np.arange(24), training_ids)
            self.assertTrue(len(holdout_ids) > 0)
            self.assertFalse(set(groups[training_ids]) & set(groups[holdout_ids]))
        self.assertEqual(len(result["folds"]), 3)
        self.assertFalse(result["development_or_test_used"])
        self.assertEqual(result["new_method_count"], 0)

    def test_exact_score_tie_prefers_stronger_regularization(self):
        class ConstantEstimator:
            def set_params(self, **params): return self
            def fit(self, values, labels): return self
            def predict_proba(self, values): return np.tile([.5, .5], (len(values), 1))
        with patch("ptdialect.methods.make_estimator", return_value=ConstantEstimator()):
            result = tune_C(self.X, self.y, self.records, "D11")
        self.assertEqual(result["selected_C"], .001)

    def test_insufficient_group_support_is_rejected(self):
        records = [{"id": r["id"], "speaker_id": f"class{y}"} for r, y in zip(self.records, self.y)]
        with self.assertRaisesRegex(ValueError, "Three independent"):
            tune_C(self.X, self.y, records, "D09")

    def test_cache_miss_never_instantiates_encoder_and_hit_preserves_rows(self):
        from ptdialect import features
        identity = {"feature": "mfcc", "max_seconds": 10}
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory); audio = base / "audio.bin"; audio.write_bytes(b"synthetic-cache-fixture")
            record = {"id": "one", "path": str(audio)}
            cache = base / "cache"; cache.mkdir()
            with patch.object(features, "_identity", return_value=identity), patch.object(features, "_FrozenEncoder", side_effect=AssertionError("encoder forbidden")) as encoder:
                with self.assertRaises(CacheUnavailable):
                    load_cached_features([record], "mfcc", cache)
                segment = json.dumps({"start": 0, "end": None}, sort_keys=True)
                key = hashlib.sha256((json.dumps(identity, sort_keys=True) + features._digest(audio) + segment).encode()).hexdigest()
                np.savez(cache / f"{key}.npz", features=np.arange(140, dtype=np.float32))
                (cache / f"{key}.json").write_text(json.dumps(identity))
                matrix, ids, stored_identity = load_cached_features([record], "mfcc", cache)
                encoder.assert_not_called()
        self.assertEqual(ids, ["one"])
        self.assertEqual(stored_identity, identity)
        np.testing.assert_array_equal(matrix[0], np.arange(140))


if __name__ == "__main__":
    unittest.main()
