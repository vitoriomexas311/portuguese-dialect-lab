"""Abstention is an error on full-cohort scores, never a dropped example."""
import unittest
from unittest.mock import patch
import numpy as np
from sklearn.metrics import f1_score as actual_f1

from ptdialect.metrics import bootstrap_f1, deployed_detection_metrics, detection_metrics


class DeployedMetricTests(unittest.TestCase):
    def setUp(self):
        self.y = np.array([0, 0, 1, 1])
        self.p = np.array([[.95, .05], [.6, .4], [.05, .95], [.4, .6]])
        self.speakers = ["a", "a", "b", "b"]
        self.labels = ["A", "B"]

    def test_all_abstain_has_zero_full_scores_and_undefined_accepted_accuracy(self):
        result = deployed_detection_metrics(self.y, self.p, self.speakers, self.labels, 1.01)
        for field in ("speaker_balanced_macro_f1", "balanced_accuracy", "accuracy", "coverage"):
            self.assertEqual(result[field], 0)
        self.assertIsNone(result["accepted_only_accuracy"])
        self.assertEqual(result["abstained_clips"], 4)
        np.testing.assert_allclose(result["confusion_matrix_with_abstention"], [[0, 0, 1], [0, 0, 1]])

    def test_partial_abstention_keeps_false_negatives_for_each_reference_class(self):
        result = deployed_detection_metrics(self.y, self.p, self.speakers, self.labels, .9)
        self.assertAlmostEqual(result["speaker_balanced_macro_f1"], 2 / 3)
        self.assertEqual(result["per_class_recall"], {"A": .5, "B": .5})
        self.assertEqual(result["accuracy"], .5)
        self.assertEqual(result["coverage"], .5)
        self.assertEqual(result["accepted_only_accuracy"], 1)
        self.assertEqual(result["accepted_clips"], 2)

    def test_no_abstention_matches_legacy_closed_set_values(self):
        deployed = deployed_detection_metrics(self.y, self.p, self.speakers, self.labels, 0)
        closed = detection_metrics(self.y, self.p, self.speakers, self.labels)
        for field in ("speaker_balanced_macro_f1", "balanced_accuracy", "accuracy", "per_class_recall"):
            self.assertEqual(deployed[field], closed[field])
        self.assertEqual(deployed["coverage"], 1)

    def test_fixed_threshold_bootstrap_and_duplicate_groups_preserve_weight(self):
        y = np.array([0, 0, 0, 1, 1]); speakers = ["a", "a", "b", "c", "d"]
        p = np.array([[.8, .2], [.8, .2], [.95, .05], [.05, .95], [.3, .7]])
        class Repeated:
            def choice(self, candidates, size, replace=True): return np.repeat(candidates[0], size)
        observed = []
        def capture(target, prediction, **kwargs):
            if len(target) == 6:
                observed.append(kwargs["sample_weight"])
            return actual_f1(target, prediction, **kwargs)
        with patch("ptdialect.metrics.np.random.default_rng", return_value=Repeated()), patch("ptdialect.metrics.f1_score", side_effect=capture):
            result = bootstrap_f1(y, p, speakers, self.labels, n=1, threshold=.9)
        self.assertEqual(result["low"], .5)
        self.assertEqual(result["high"], .5)
        self.assertEqual(result["fixed_threshold"], .9)
        self.assertFalse(result["threshold_refitted_in_resamples"])
        np.testing.assert_allclose(observed[0], [.5, .5, .5, .5, 1, 1])
        all_rejected = bootstrap_f1(self.y, self.p, self.speakers, self.labels, n=10, threshold=1.01)
        self.assertEqual((all_rejected["low"], all_rejected["high"]), (0, 0))

    def test_invalid_policy_threshold_rejected(self):
        for threshold in (-1, 1.1, np.nan, True, None):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                deployed_detection_metrics(self.y, self.p, self.speakers, self.labels, threshold)


if __name__ == "__main__": unittest.main()
