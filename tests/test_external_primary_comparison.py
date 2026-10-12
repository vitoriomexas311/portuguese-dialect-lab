"""Synthetic identity/cache/guard fixtures; no real challenge or detector work."""
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ptdialect import external_primary_comparison as contrast, features
from ptdialect.io import write_json


class NoQuality(dict):
    def get(self,key,*args):
        if key in {'metrics','closed_set_metrics','deployed_metrics','predictions','confidence_interval'}:
            raise AssertionError('Canonical quality must not be inspected')
        return super().get(key,*args)
    def __getitem__(self,key):
        if key in {'metrics','predictions'}: raise AssertionError('Canonical quality must not be inspected')
        return super().__getitem__(key)


class ExternalPrimaryControls(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        prior=Path.cwd();os.chdir(self.tmp.name);self.addCleanup(os.chdir,prior)
        self.identities={name:dict(feature=name,model_id='fixture:'+name,revision='a'*40,implementation_sha256='b'*64,
            max_seconds=10,sample_rate=16000,versions={'fixture':'synthetic'}) for name in contrast.WIDTHS}
        self.selection=dict(finalists=list(contrast.METHODS),benchmark_track='primary',benchmark_identity='national',manifest_digest='manifest',
            test_recipe=dict(labeled_fraction=.8),selected_feature_revisions={},selected_estimator_parameters={},selected_feature_model_overrides={})
        for method,parts in contrast.COMPONENTS.items():
            self.selection['selected_feature_revisions'][method]={self.identities[name]['model_id']:'a'*40 for name in parts}
        self.calibration=dict(split='dev',benchmark_identity='national',ordered_id_digest='dev-ids',ordered_speaker_digest='dev-groups',speaker_set_digest='dev-unique',clips=4,speakers=4)
        self.rows={}
        for method,parts in contrast.COMPONENTS.items():
            artifact=Path('private')/(method+'.joblib');artifact.parent.mkdir(exist_ok=True);artifact.write_bytes(('literal metadata fixture '+method).encode())
            self.rows[method]=NoQuality(status='completed',method_id=method,evaluation_split='test',seed=42,condition_seconds=10,labeled_fraction=.8,
                selection_freeze=self.selection,labels=contrast.LABELS,benchmark_identity='national',manifest_digest='manifest',
                feature_identities=[self.identities[name] for name in parts],estimator_parameters={},feature_model_overrides={},
                feature_override_helper_sha256='c'*64,feature='multi_encoder_qwen' if method=='D38' else 'multi_encoder' if method=='D34' else 'whisper',
                training_digest='matched-train',evaluation_digest='matched-test',training_clips=8,training_speakers=6,evaluation_clips=4,
                calibration_identity=self.calibration,code_commit='synthetic-source',temperature={'T':2.},abstention_threshold={'threshold':.8},
                model_artifact=str(artifact),model_artifact_sha256=contrast.sha(artifact),metrics={'DO_NOT_READ_QUALITY':.99},predictions=['DO_NOT_READ_IDS'])

    def test_planning_whitelists_metadata_without_touching_quality(self):
        candidates={method:contrast.canonical_metadata(row,self.selection) for method,row in self.rows.items()}
        self.assertEqual(set(contrast.matched_candidates(candidates)),set(contrast.WIDTHS))
        public=json.dumps(candidates)
        self.assertNotIn('DO_NOT_READ',public)
        self.assertEqual({row['matched_population']['training_digest'] for row in candidates.values()},{'matched-train'})

    def test_mismatched_budget_seed_train_calibration_or_cohort_blocks_all(self):
        for field,bad in (('labeled_fraction',1.),('seed',17),('condition_seconds',3),('labels',['regional-a','regional-b'])):
            changed=NoQuality(self.rows['D11']);changed[field]=bad
            with self.subTest(field=field),self.assertRaises(contrast.ContrastUnavailable):
                contrast.canonical_metadata(changed,self.selection)
        candidates={method:contrast.canonical_metadata(row,self.selection) for method,row in self.rows.items()}
        for field,bad in (('training_digest','other'),('evaluation_digest','other'),('calibration_identity',dict(self.calibration,ordered_id_digest='other'))):
            changed=copy.deepcopy(candidates);changed['D34']['matched_population'][field]=bad
            with self.subTest(field=field),self.assertRaisesRegex(contrast.ContrastUnavailable,'population'):
                contrast.matched_candidates(changed)
        candidates.pop('D34')
        with self.assertRaisesRegex(contrast.ContrastUnavailable,'three'):contrast.matched_candidates(candidates)

    def test_metadata_plan_loads_no_artifact_or_external_result_and_cannot_be_late(self):
        write_json('primary.json',self.selection);write_json('private-cohort.json',[])
        main_selection=dict(finalists=['D38'],test_recipe={'labeled_fraction':1.});write_json('main-selection.json',main_selection)
        external=dict(schema='chosen-national-voxforge-freeze-v1',quality_scored=False,
            header_audit=dict(clips=830,accounts=92,by_label={'pt-BR':{'clips':814,'accounts':90},'pt-PT':{'clips':16,'accounts':2}}),
            artifact_expected={'feature_identities':list(self.identities.values())},private_cohort='private-cohort.json',private_cohort_sha256=contrast.sha('private-cohort.json'),
            artifact_sha256='d'*64,challenge_identity='challenge',ordered_challenge_id_digest='order',
            test_selection='main-selection.json',test_selection_sha256=contrast.sha('main-selection.json'))
        write_json('freeze.json',external);Path('protocol.md').write_text('synthetic protocol');Path('requirements.lock.txt').write_text('synthetic exact lock')
        paths=[]
        for method,row in self.rows.items():
            path=method+'-canonical.json';write_json(path,dict(row));paths.append(path)
        with patch.object(contrast,'read_committed_json',side_effect=lambda path:json.loads(Path(path).read_text())),\
             patch.object(contrast,'revision',return_value='synthetic-source'),patch.object(contrast,'PROTOCOL','protocol.md'),\
             patch('ptdialect.inference.load_detector',side_effect=AssertionError('No artifact loading during plan')):
            result=contrast.create_plan('primary.json','freeze.json','plan.json',canonical_paths=paths)
            self.assertFalse(result['quality_accessed_for_planning']);self.assertFalse(result['model_loaded'])
            self.assertNotIn('DO_NOT_READ',json.dumps(result))
            write_json('result.json',{'status':'running'})
            with self.assertRaisesRegex(contrast.ContrastUnavailable,'predeclared'):
                contrast.create_plan('primary.json','freeze.json','late-plan.json',canonical_paths=paths)

    def test_direct_cache_reader_matches_frozen_extractor_key_without_audio(self):
        identity=self.identities['whisper'];row=dict(id='PRIVATE_CLIP',path='unopened.wav',audio_sha256='e'*64)
        cache=Path('cache');cache.mkdir();key=contrast.cache_key(identity,row)
        np.savez_compressed(cache/(key+'.npz'),features=np.arange(1536,dtype=np.float32))
        write_json(cache/(key+'.json'),identity)
        with contrast.strict_cache_only() as calls:
            matrix,audit=contrast.read_component_cache([row],identity,cache)
        self.assertEqual(calls,{})
        self.assertEqual(audit['computed'],0);self.assertEqual(audit['cache_hits'],1)
        with patch.object(features,'_identity',return_value=identity),patch.object(features,'_digest',return_value=row['audio_sha256']),\
             patch.object(features,'_audio',side_effect=AssertionError('No audio decode')),\
             patch.object(features,'_FrozenEncoder',side_effect=AssertionError('No model')):
            actual,ids=features.build_features([row],'whisper',cache)
        np.testing.assert_array_equal(matrix,actual);self.assertEqual(ids,['PRIVATE_CLIP'])
        (cache/(key+'.npz')).unlink()
        with contrast.strict_cache_only() as calls:
            with self.assertRaisesRegex(contrast.ContrastUnavailable,'missing'):
                contrast.read_component_cache([row],identity,cache)
        self.assertEqual(calls,{})

    def test_guards_deny_extraction_hub_workers_calibration_and_restore(self):
        import subprocess,huggingface_hub
        from ptdialect import mlx_features,calibration
        original=features._audio
        with contrast.strict_cache_only() as calls:
            for invoke in (lambda:features._audio({}),lambda:features.build_features([],None,None),
                           lambda:mlx_features._runtime(None),lambda:subprocess.run(['must-not-run']),
                           lambda:huggingface_hub.HfApi().model_info('must-not-resolve'),
                           lambda:calibration.fit_temperature(None,None,None)):
                with self.assertRaises(contrast.ContrastUnavailable):invoke()
        self.assertEqual(sum(calls.values()),6);self.assertIs(features._audio,original)

    def test_cache_miss_prevents_all_head_prediction_and_any_quality(self):
        plan=dict(external_freeze=dict(path='freeze.json',sha256='a'*64),component_identities=self.identities)
        external={'artifact_sha256':'b'*64};main=dict(status='completed',freeze_sha256='a'*64,whole_cohort_clips=830,artifact_sha256='b'*64)
        Path('plan.json').write_text('{}')
        with patch.object(contrast,'revision',return_value='synthetic-source'),patch.object(contrast,'environment',return_value={}),\
             patch.object(contrast,'load_plan',return_value=(plan,external)),patch.object(contrast,'read_committed_json',return_value=main),\
             patch.object(contrast,'frozen_rows',return_value=[dict(id='PRIVATE_CLIP')]),\
             patch.object(contrast,'read_component_cache',side_effect=contrast.ContrastUnavailable('cache missing')),\
             patch('ptdialect.inference.load_detector',side_effect=AssertionError('No head loading on missing cache')) as load,\
             patch('ptdialect.metrics.detection_metrics',side_effect=AssertionError('No partial quality')) as score:
            result=contrast.worker('plan.json','attempt.json',allocation_tag='synthetic-cheap-allocation')
        self.assertEqual(result['status'],'blocked_cache_only');self.assertFalse(result['quality_scored'])
        load.assert_not_called();score.assert_not_called()

    def test_complete_cached_fixture_uses_all_three_stored_temperatures_and_thresholds(self):
        #830 literal rows preserve the actual protocol size/support, without
        #opening any real corpus or loading a trained model.
        rows=[dict(id=f'PRIVATE_CLIP_{i}',speaker_id=f'BR-{i%90}' if i<814 else f'PT-{i%2}',
                   label='pt-BR' if i<814 else 'pt-PT') for i in range(830)]
        candidates={method:contrast.canonical_metadata(row,self.selection) for method,row in self.rows.items()}
        plan=dict(external_freeze=dict(path='freeze.json',sha256='a'*64),component_identities=self.identities,
                  candidates=candidates,main_deployment_context=dict(labeled_fraction=1.,separately_reported=True))
        external={'artifact_sha256':'b'*64};main=dict(status='completed',freeze_sha256='a'*64,whole_cohort_clips=830,artifact_sha256='b'*64)
        Path('plan.json').write_text('{}');write_json('result.json',main)
        class LiteralHead:
            classes_=np.array([0,1])
            def fit(self,*args):raise AssertionError('Never refit cached external heads')
            def predict_proba(self,X):return np.array([[.9,.1]])
        def load(path):
            method=Path(path).stem;item=candidates[method]
            return dict(item['expected'],estimator=LiteralHead(),duration=10,feature_width=item['feature_width']),item['artifact']['sha256']
        def cache(records,identity,directory):
            return np.zeros((830,contrast.WIDTHS[identity['feature']]),np.float32),dict(feature=identity['feature'],computed=0,cache_hits=830)
        def validate(artifact,expected):
            method=next(method for method in candidates if candidates[method]['expected']==expected)
            return candidates[method]['feature_revisions'],.8
        with patch.object(contrast,'revision',return_value='synthetic-source'),patch.object(contrast,'environment',return_value={}),\
             patch.object(contrast,'load_plan',return_value=(plan,external)),patch.object(contrast,'read_committed_json',return_value=main),\
             patch.object(contrast,'frozen_rows',return_value=rows),patch.object(contrast,'read_component_cache',side_effect=cache),\
             patch('ptdialect.inference.load_detector',side_effect=load),patch('ptdialect.external_challenge.validate_artifact',side_effect=validate),\
             patch('ptdialect.metrics.bootstrap_f1',return_value={'resamples':1000,'unit':'speaker','fixture':True}) as bootstrap:
            result=contrast.worker('plan.json','all-three.json',allocation_tag='synthetic-cheap-allocation')
        self.assertEqual(result['status'],'completed',result.get('error'));self.assertEqual(set(result['methods']),set(contrast.METHODS))
        self.assertEqual(result['forbidden_calls'],{});self.assertEqual(bootstrap.call_count,6)
        for call in bootstrap.call_args_list:self.assertEqual(call.kwargs['n'],1000)
        for value in result['methods'].values():
            self.assertEqual(value['deployed_metrics']['coverage'],0)
            self.assertEqual(value['deployed_metrics']['accuracy'],0)
            self.assertIsNone(value['deployed_metrics']['accepted_only_accuracy'])
        self.assertEqual(len(result['anonymous_predictions']),830)
        for value in result['anonymous_predictions'][0]['methods'].values():
            np.testing.assert_allclose(value['probabilities'],[.75,.25]);self.assertFalse(value['accepted'])
        self.assertNotIn('PRIVATE_CLIP_',json.dumps(result))


if __name__=='__main__':unittest.main()
