"""New AL mode uses genuine D27 probabilities while legacy behavior stays fixed."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from active_fixture import run_fixture
from ptdialect import active,features,mlx_features
from ptdialect.active_fusion import fit_d27,component_probabilities,cached_multi_features,ActiveCacheUnavailable
from ptdialect.methods import make_estimator


class ActiveD27Controls(unittest.TestCase):
    def test_legacy_default_matches_preextension_synthetic_contract(self):
        expected=json.loads((Path(__file__).parent/'fixtures/active-legacy-contract.json').read_text())['outputs']
        self.assertEqual(run_fixture(active),expected)

    def test_factory_fits_true_independent_heads_on_revealed_raw_blocks(self):
        rng=np.random.default_rng(5);X=rng.normal(size=(12,5120)).astype(np.float32);y=np.repeat([0,1],6)
        with patch('ptdialect.methods.make_estimator',wraps=make_estimator) as factory:
            geometry,model=fit_d27(X,y,2,42)
        factory.assert_called_once_with('D27',2,42)
        self.assertEqual(len(model.models_),3)
        self.assertEqual([m.model_.max_iter for m in model.models_],[400]*3)
        np.testing.assert_allclose(geometry.mean_,X.mean(axis=0,dtype=np.float64))
        member=component_probabilities(model,X[:3])
        np.testing.assert_allclose(member.mean(axis=0),model.predict_proba(X[:3]),atol=1e-7)

    def test_actual_component_committee_never_fits_legacy_regularization_models(self):
        X=np.zeros((5,4));pool=np.array([2,3,4]);labeled=[0,1]
        pp=np.array([[[.6,.4],[.7,.3],[.9,.1]],[[.4,.6],[.8,.2],[.8,.2]],[[.5,.5],[.6,.4],[.7,.3]]])
        with patch.object(active,'LogisticRegression',side_effect=AssertionError('legacy refit forbidden')):
            order=active._score_order('committee',X,labeled,pool,np.array([0,1]),pp.mean(0),np.random.default_rng(42),42,committee_probabilities=pp)
        self.assertEqual(set(order),{0,1,2})
        with self.assertRaises(ValueError):
            active._score_order('committee',X,labeled,pool,np.array([0,1]),np.full((3,2),.5),np.random.default_rng(42),42,committee_probabilities=pp)

    def test_cache_only_lock_bypass_stays_inside_all_denial_guards(self):
        original=(features._model_lock,features._FrozenEncoder,features._audio,mlx_features._execute)
        for name in ('_audio','_FrozenEncoder','mlx_execute'):
            with self.subTest(name=name):
                def build(records,feature,cache):
                    with features._model_lock(cache):
                        endpoint=mlx_features._execute if name=='mlx_execute' else getattr(features,name)
                        endpoint({'path':'must-not-open'})
                with tempfile.TemporaryDirectory() as directory:
                    with self.assertRaises(ActiveCacheUnavailable) as caught:
                        cached_multi_features([dict(id='x',path='unopened',duration=1)],Path(directory),build)
                self.assertEqual(caught.exception.audit['forbidden_calls'],{name:1})
                self.assertEqual(caught.exception.audit['read_only_lock_bypasses'],1)
                self.assertEqual((features._model_lock,features._FrozenEncoder,features._audio,mlx_features._execute),original)
        with self.assertRaises(ActiveCacheUnavailable):
            cached_multi_features([dict(id='x',path='unopened',label='hidden')],'unused',build)

    def test_missing_cache_provenance_cannot_create_a_curve(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ActiveCacheUnavailable,'all-hit events'):
                cached_multi_features([dict(id='x',path='unopened',duration=1)],Path(directory),
                    lambda records,name,cache:(np.zeros((1,5120)),['x']))

    def test_mode_feature_constraint_and_separate_synthetic_output_profile(self):
        with patch.object(active,'read_jsonl',side_effect=AssertionError('reject before data access')):
            with self.assertRaises(ValueError):active.simulate('unopened',feature='whisper',detector_method='D27')
        outputs=run_fixture(active,width=5120,detector_method='D27')
        self.assertEqual(len(outputs),6)
        original=json.loads((Path(__file__).parent/'fixtures/active-legacy-contract.json').read_text())['outputs']
        initial=original[0]['initial_seed_digest']
        for row in outputs:
            self.assertEqual(row['status'],'completed')
            self.assertEqual(row['detector_method'],'D27')
            self.assertEqual(row['initial_seed_digest'],initial)
            self.assertTrue(row['output_namespace'].endswith('-multi_encoder-D27'))
            self.assertEqual(row['feature_audit']['forbidden_calls'],{})
            self.assertEqual(row['feature_audit']['read_only_lock_bypasses'],3)
            self.assertEqual(len(row['feature_audit']['feature_identities']),3)
            self.assertEqual(row['feature_audit']['model_definition']['heads'],3)


if __name__=='__main__':unittest.main()
