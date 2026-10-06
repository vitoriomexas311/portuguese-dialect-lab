"""Synthetic train-only projection, distance math, and paired novelty contracts."""
import unittest
import numpy as np
from sklearn.covariance import LedoitWolf
from ptdialect.metrics import speaker_weights
from ptdialect.open_set import METRICS, bootstrap_metrics, known_coverage_threshold
from ptdialect.novelty_study import (TrainDistances, novelty_threshold, selector_metrics,
                                     paired_bootstrap, SELECTORS)


class NoveltyTests(unittest.TestCase):
    def test_train_only_scaler_projection_and_within_class_covariance(self):
        rng=np.random.default_rng(42);X=rng.normal(size=(18,8));y=np.repeat(np.arange(3),6)
        model=TrainDistances().fit(X,y)
        np.testing.assert_allclose(model.scaler_.mean_,X.mean(axis=0))
        self.assertEqual(model.audit_['projection_dimension'],8)
        Z=model.pca_.transform(model.scaler_.transform(X))
        residual=Z-np.array([Z[y==k].mean(axis=0) for k in y])
        expected=LedoitWolf(assume_centered=True).fit(residual)
        np.testing.assert_allclose(model.covariance_.covariance_,expected.covariance_)
        before=(model.scaler_.mean_.copy(),model.pca_.components_.copy(),model.covariance_.covariance_.copy())
        model.score(X[:2]+1000)
        for actual,stored in zip((model.scaler_.mean_,model.pca_.components_,model.covariance_.covariance_),before):
            np.testing.assert_array_equal(actual,stored)

    def test_distances_match_direct_math_and_query_batch_has_no_neighbors(self):
        rng=np.random.default_rng(17);X=rng.normal(size=(12,6));y=np.repeat([0,1],6);query=rng.normal(size=(4,6))
        model=TrainDistances().fit(X,y);scores=model.score(query)
        Z=model.pca_.transform(model.scaler_.transform(query))
        distances=[]
        for vector in Z:
            distances.append(min((vector-c)@model.covariance_.precision_@(vector-c) for c in model.centroids_))
        np.testing.assert_allclose(scores['within_class_mahalanobis'],distances)
        unit=Z/np.linalg.norm(Z,axis=1)[:,None]
        brute=np.sort(np.clip(1-unit@model.normalized_train_.T,0,2),axis=1)[:,:5].mean(axis=1)
        np.testing.assert_allclose(scores['cosine_neighbors'],brute)
        for selector in scores:
            np.testing.assert_allclose(model.score(query[:1])[selector],scores[selector][:1])
        tiny=TrainDistances().fit(X[:3],np.array([0,0,1]));self.assertEqual(tiny.k_,3)
        self.assertEqual(tiny.audit_['projection_dimension'],2)
        with self.assertRaises(ValueError):TrainDistances().fit(np.ones((4,3)),[0,0,1,1])
        with self.assertRaises(ValueError):model.score(np.zeros((2,7)))

    def test_lower_novelty_threshold_only_known_and_rejections_wrong(self):
        self.assertEqual(novelty_threshold([1.,2.,3.,3.,8.],np.ones(5),.8),3.)
        truth=np.array(['a','b','u','u']);p=np.array([[.9,.1],[.2,.8],[.7,.3],[.4,.6]])
        scores=np.array([2.,4.,3.,9.]);threshold=novelty_threshold(scores[:2],np.ones(2))
        metric=selector_metrics(truth,p,np.ones(4),['a','b'],scores,threshold)
        self.assertEqual(threshold,4.);self.assertEqual(metric['unknown_false_accept_rate'],.5)
        self.assertEqual(metric['known_accuracy_rejections_wrong'],1.)
        metric=selector_metrics(truth,p,np.ones(4),['a','b'],scores,2.)
        self.assertEqual(metric['known_accuracy_rejections_wrong'],.5)
        self.assertEqual(metric['known_closed_accuracy'],1.)
        with self.assertRaises(ValueError):novelty_threshold([],[])

    def test_shared_group_bootstrap_reproduces_confidence_and_zero_paired_delta(self):
        truth=np.array(['a','a','b','b','u','u']);groups=np.array(['a0','a1','b0','b1','u0','u1'])
        confidence=np.array([.9,.7,.8,.6,.65,.55]);p=np.c_[confidence,1-confidence];w=speaker_weights(groups)
        known=truth!='u';threshold=known_coverage_threshold(confidence[known],w[known])
        score=1-confidence;novelty_t=novelty_threshold(score[known],w[known]);self.assertAlmostEqual(novelty_t,1-threshold)
        old=bootstrap_metrics(truth,p,groups,['a','b'],threshold,resamples=80,seed=42)
        scores={name:score.copy() for name in SELECTORS};thresholds={name:novelty_t for name in SELECTORS}
        new=paired_bootstrap(truth,p,groups,['a','b'],scores,thresholds,resamples=80)
        for metric in METRICS:
            for bound in ('low','high'):
                self.assertAlmostEqual(old['intervals'][metric][bound],new['intervals']['max_probability'][metric][bound])
                for selector in SELECTORS[1:]:self.assertEqual(new['paired_intervals'][selector][metric][bound],0.)
        self.assertTrue(new['shared_draws_for_all_selectors'])
        self.assertFalse(new['transforms_heads_thresholds_refitted'])


if __name__=='__main__':unittest.main()
