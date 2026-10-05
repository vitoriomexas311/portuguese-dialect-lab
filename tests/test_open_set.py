"""Synthetic unknown-class, group bootstrap, and train exclusion safeguards."""
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from ptdialect.open_set import (known_coverage_threshold, open_set_metrics,
                               bootstrap_metrics, run)
from ptdialect.metrics import speaker_weights


class OpenSetTests(unittest.TestCase):
    def test_known_threshold_coverage_ties_and_no_unknown_inputs(self):
        confidence = np.array([.9, .8, .7, .7, .4])
        weights = np.array([1., 1., 1., 1., 1.])
        threshold = known_coverage_threshold(confidence, weights, .8)
        self.assertEqual(threshold, .7)
        self.assertGreaterEqual(weights[confidence >= threshold].sum() / weights.sum(), .8)
        # Unknown values are not supplied to the threshold function at all.
        for unknown_confidence in ([.99, .99], [.26, .26]):
            p = np.array([[.9, .1], [.8, .2], [unknown_confidence[0], 1-unknown_confidence[0]],
                          [unknown_confidence[1], 1-unknown_confidence[1]]])
            known = np.array([True, True, False, False])
            self.assertEqual(known_coverage_threshold(p[known].max(axis=1), np.ones(2)), .8)

    def test_unknown_gold_never_coerced_and_known_rejections_wrong(self):
        truth = np.array(['a', 'b', 'unseen', 'unseen'])
        p = np.array([[.9,.1],[.45,.55],[.51,.49],[.8,.2]])
        result = open_set_metrics(truth, p, np.ones(4), ['a','b'], .6)
        self.assertEqual(result['known_closed_accuracy'], 1.)
        self.assertEqual(result['known_accuracy_rejections_wrong'], .5)
        self.assertEqual(result['known_coverage'], .5)
        self.assertEqual(result['known_accepted_only_accuracy'], 1.)
        self.assertEqual(result['unknown_false_accept_rate'], .5)
        self.assertEqual(result['novelty_auroc'], .75)
        with self.assertRaisesRegex(ValueError, 'Both known and unknown'):
            open_set_metrics(truth[:2], p[:2], np.ones(2), ['a','b'], .6)

    def test_bootstrap_is_grouped_and_clip_duplication_does_not_add_people(self):
        truth = np.array(['a','a','a','a','b','b','u','u','u'])
        speakers = np.array(['a0','a0','a1','a1','b0','b1','u0','u0','u1'])
        confidence = np.array([.9,.9,.6,.6,.8,.5,.7,.7,.55])
        p = np.c_[confidence, 1-confidence]
        first = bootstrap_metrics(truth, p, speakers, ['a','b'], .6, resamples=100, seed=42)
        # Duplicate a literal existing observation, not an independent group.
        second = bootstrap_metrics(np.r_[truth, truth[:1]], np.r_[p, p[:1]],
                                   np.r_[speakers, speakers[:1]], ['a','b'], .6, resamples=100, seed=42)
        for metric in first['intervals']:
            for bound in ('low','high'):
                self.assertAlmostEqual(first['intervals'][metric][bound], second['intervals'][metric][bound])
            self.assertEqual(first['intervals'][metric]['valid_draws'], 100)
        self.assertTrue(first['stratified_by_original_reference_class'])
        self.assertFalse(first['threshold_refitted'])
        with self.assertRaisesRegex(ValueError, 'one reference class'):
            bootstrap_metrics(['a','u'], [[.9,.1],[.8,.2]], ['same','same'], ['a','b'], .6, resamples=1)

    def test_every_fit_excludes_complete_unknown_label_and_pool(self):
        train = [dict(id=f'train-{k}-{i}', label=f'label-{k}', speaker_id=f'train-group-{k}-{i}')
                 for k in range(5) for i in range(2)]
        dev = [dict(id=f'dev-{k}-{i}', label=f'label-{k}', speaker_id=f'dev-group-{k}-{i}')
               for k in range(5) for i in range(2)]
        labels = [f'label-{k}' for k in range(5)]
        # Both feature blocks expose the original class as a literal synthetic
        # marker, allowing an independent assertion on actual fit arguments.
        matrix = np.zeros((20, 5120), np.float32)
        matrix[:, 0] = matrix[:, -1536] = np.tile(np.repeat(np.arange(5), 2), 2)
        fits = []
        class Probe:
            classes_ = np.arange(4)
            def fit(self, X, y):
                observed = sorted(set(X[:, 0].astype(int)))
                assert len(observed) == 4
                assert set(y) == set(range(4))
                for marker, encoded in zip(X[:,0].astype(int), y):
                    assert observed[int(encoded)] == marker
                fits.append(observed)
                return self
            def predict_proba(self, X):
                return np.tile([.4,.3,.2,.1], (len(X),1))
        with tempfile.TemporaryDirectory() as folder, \
             patch('ptdialect.open_set.prepare_cohort', return_value=(train,dev,labels)), \
             patch('ptdialect.open_set._cached_matrix', return_value=(matrix,[])), \
             patch('ptdialect.methods.make_estimator', side_effect=lambda *a: Probe()), \
             patch('ptdialect.open_set.bootstrap_metrics', return_value={}), \
             patch('ptdialect.open_set.render'):
            report = run('unused', folder)
        self.assertEqual(len(fits), 10)
        for i, observed in enumerate(fits):
            self.assertNotIn(i // 2, observed)
        self.assertEqual(report['status'], 'completed')
        self.assertEqual(len(report['fits']), 10)
        self.assertTrue(all(r['unknown_train_rows_removed'] == 2 for r in report['fits']))


if __name__ == '__main__':
    unittest.main()
