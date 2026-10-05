import unittest
from unittest.mock import patch

import numpy as np
from sklearn.base import clone

from ptdialect import features
from ptdialect.estimators import FeatureFusion
from ptdialect.tuning import tune_C


class FusionTuning(unittest.TestCase):
    def test_default_is_preserved_and_C_reaches_all_three_heads(self):
        rng = np.random.default_rng(17)
        X = rng.normal(size=(90, 6))
        y = (X[:, 0] + X[:, 2] + X[:, 4] > 0).astype(int)
        with patch.dict(features.FEATURE_BLOCKS, multi_encoder=(2, 2, 2)):
            default = FeatureFusion(2, 42, 'D27').fit(X, y)
            explicit = FeatureFusion(2, 42, 'D27', C=1).fit(X, y)
            strong = clone(FeatureFusion(2, 42, 'D27', C=.001)).fit(X, y)
            np.testing.assert_allclose(default.predict_proba(X), explicit.predict_proba(X), atol=1e-12)
            self.assertEqual([m.model_.C for m in strong.models_], [.001]*3)
            self.assertGreater(np.max(np.abs(strong.predict_proba(X)-default.predict_proba(X))), .01)
            self.assertEqual(list(strong.classes_), [0, 1])

    def test_invalid_or_ambiguous_fusion_C_cannot_silently_change_another_method(self):
        for C in (0, -1, True, 'bad', float('nan')):
            with self.assertRaises(ValueError):
                FeatureFusion(2, mode='D27', C=C).fit(np.zeros((4, 6)), [0, 0, 1, 1])
        with self.assertRaises(ValueError):
            FeatureFusion(2, mode='D26', C=1).fit(np.zeros((4, 6)), [0, 0, 1, 1])

    def test_grouped_fusion_tuning_uses_training_groups_only(self):
        rng = np.random.default_rng(42)
        rows, targets = [], []
        for label in range(2):
            for group in range(6):
                for clip in range(3):
                    rows.append(dict(id=f'{label}-{group}-{clip}', speaker_id=f'{label}-{group}'))
                    targets.append(label)
        X = rng.normal(size=(len(rows), 6)) + np.asarray(targets)[:, None]
        with patch.dict(features.FEATURE_BLOCKS, multi_encoder=(2, 2, 2)):
            result = tune_C(X, targets, rows, 'D27', grid=[.01, 1])
        self.assertIn(result['selected_C'], [.01, 1])
        self.assertFalse(result['development_or_test_used'])
        self.assertTrue(all(not f['speaker_overlap'] for f in result['folds']))
        self.assertEqual(result['new_method_count'], 0)


if __name__ == '__main__':
    unittest.main()
