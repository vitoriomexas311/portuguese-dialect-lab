"""Runnable fixed-fusion contracts use synthetic matrices and mock metadata, no encoders."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from ptdialect import extended_features as route,features,feature_dispatch,inference,runner
from ptdialect.benchmark import benchmark_identity,DataError
from ptdialect.costs import build_cost_table,feature_cost
from ptdialect.estimators import EstimatorAdapter,FeatureFusion,MethodBlocked
from ptdialect.four_encoder import FourEncoderFusion,WIDTHS
from ptdialect.mlx_features import PIN


def identities():
    return [dict(feature=name,model_id=route.MODEL_IDS[name],revision=PIN if name=='qwen_encoder' else 'a'*40,
                 versions={'fixture':name},implementation_sha256='f'*64,device='mlx-metal' if name=='qwen_encoder' else 'cpu',max_seconds=10)
            for name in route.COMPONENTS]


class FourEncoderControls(unittest.TestCase):
    def test_refit_matches_independent_original_d27_and_qwen_on_synthetic_data(self):
        rng=np.random.default_rng(42);y=np.repeat(np.arange(3),5)
        X=rng.normal(size=(15,sum(WIDTHS))).astype(np.float32)+y[:,None]
        fitted=FourEncoderFusion(3,42).fit(X,y)
        original=FeatureFusion(3,42,'D27').fit(X[:,:5120],y)
        qwen=EstimatorAdapter(3,42).fit(X[:,5120:],y)
        np.testing.assert_allclose(fitted.predict_proba(X),.75*original.predict_proba(X[:,:5120])+.25*qwen.predict_proba(X[:,5120:]),atol=1e-12)
        self.assertEqual([model.model_.C for model in fitted.models_],[1]*4)
        before=[model.scaler_.mean_.copy() for model in fitted.models_]
        fitted.predict_proba(X+100)
        for model,expected in zip(fitted.models_,before):np.testing.assert_array_equal(model.scaler_.mean_,expected)
        with self.assertRaisesRegex(ValueError,'unsupported'):fitted.set_params(C=.1)
        with self.assertRaisesRegex(MethodBlocked,'every declared class'):FourEncoderFusion(3).fit(X[:10],y[:10])

    def test_router_preserves_legacy_and_all_component_order_pins_and_scope(self):
        sentinel=object()
        with patch.object(feature_dispatch,'build_features',return_value=sentinel) as build:
            self.assertIs(route.build_features([],'mfcc','cache'),sentinel)
            build.assert_called_once_with([],'mfcc','cache',duration=None,revisions=None)
        records=[dict(id='one',path='unused',duration=3)]
        pins={r['model_id']:r['revision'] for r in identities()};original=features.MODEL_REVISIONS;old=dict(original);duration=features.MAX_SECONDS
        def build(rows,name,cache):
            self.assertEqual(features.MAX_SECONDS,3)
            self.assertEqual(features.MODEL_REVISIONS,pins)
            return np.ones((1,5120 if name=='multi_encoder' else 2048),np.float32),['one']
        with patch.object(feature_dispatch,'build_features',side_effect=build):
            matrix,ids=route.build_features(records,route.NAME,'cache',duration=3,revisions=pins)
        self.assertEqual(matrix.shape,(1,7168));self.assertEqual(ids,['one'])
        self.assertIs(features.MODEL_REVISIONS,original);self.assertEqual(dict(original),old);self.assertEqual(features.MAX_SECONDS,duration)
        with patch.object(feature_dispatch,'build_features',side_effect=AssertionError('must reject before extraction')):
            with self.assertRaises(DataError):route.build_features(records,route.NAME,'cache',duration=30)
            with self.assertRaises(DataError):route.build_features([dict(records[0],label='forbidden')],route.NAME,'cache')
        with patch.object(feature_dispatch,'build_features',return_value=(np.zeros((1,5120)),['wrong'])):
            with self.assertRaises(DataError):route.build_features(records,route.NAME,'cache')

    def test_strict_all_four_pins_and_metadata_only_component_provenance(self):
        components=identities();pins={r['model_id']:r['revision'] for r in components}
        self.assertEqual(inference._pinning({'feature_revisions':pins},route.NAME,False)[0],pins)
        for model in pins:
            missing={k:v for k,v in pins.items() if k!=model}
            with self.assertRaises(ValueError):inference._pinning({'feature_revisions':missing},route.NAME,True)
        by_name={r['feature']:r for r in components}
        with patch.object(features,'_identity',side_effect=lambda name:by_name[name]),patch('ptdialect.mlx_features.identity',return_value=by_name['qwen_encoder']) as qwen:
            actual=route.runtime_provenance(10,pins)
        self.assertEqual(route.validate_components(actual),by_name)
        qwen.assert_called_once_with(10,pins)
        with self.assertRaises(DataError):route.validate_components(components[:3])

    def test_four_component_cost_stays_unknown_without_qualified_qwen_measurement(self):
        events=[]
        for name in route.COMPONENTS[:3]:
            events.append(dict(identity=dict(feature=name,device='cpu',max_seconds=10),computed=200,
                processed_audio_seconds=100,inference_seconds=10,model_load_seconds=0))
        table=build_cost_table(events)
        self.assertTrue(feature_cost('multi_encoder',table)['known'])
        result=feature_cost(route.NAME,table)
        self.assertFalse(result['known']);self.assertIsNone(result['estimated_rtf'])
        self.assertEqual(result['components'],list(route.COMPONENTS))

    def test_frozen_source_or_scalar_override_blocks_before_features(self):
        records=[dict(id='fixture',label='A',speaker_id='fixture',recording_id='fixture',split='train',duration=1)]
        freeze=dict(finalists=['D38'],benchmark_identity=benchmark_identity(records),
            test_recipe=dict(seeds=[42],duration_seconds=[10],labeled_fraction=.8,maximum_per_label_train=150,
                             maximum_per_label_test=50,bootstrap_speaker_resamples=0),selected_feature_routing={'D38':{'invalid':'source'}})
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);manifest=root/'fixture.jsonl';manifest.write_text(json.dumps(records[0])+'\n')
            selection=root/'selection.json';selection.write_text('{}')
            with patch.object(runner,'read_committed_json',return_value=freeze),patch.object(runner,'build_features',side_effect=AssertionError('no extraction')):
                result,_=runner.experiment(manifest,'D38',output_root=root/'out',split='test',selection_file=selection)
                self.assertEqual(result['status'],'blocked_data');self.assertIn('routing/estimator',result['error'])
                result,_=runner.experiment(manifest,'D38',output_root=root/'out',regularization=.1)
                self.assertEqual(result['status'],'blocked_data');self.assertIn('scalar C',result['error'])


if __name__=='__main__':unittest.main()
