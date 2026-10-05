"""Qwen controls use fabricated arrays and fake subprocesses; no model import/load."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from ptdialect import feature_dispatch,features,mlx_features,inference
from ptdialect.mlx_runtime import pool_valid
from ptdialect.methods import METHODS,PRIMARY_METHOD_IDS,SUPPLEMENTAL_METHOD_IDS,make_estimator


class MlxFeatureControls(unittest.TestCase):
    def test_valid_output_length_excludes_padding(self):
        states=np.vstack([np.ones((1,1024)),np.ones((1,1024))*3,np.ones((1,1024))*1e6])
        vector=pool_valid(states,2,np)
        np.testing.assert_array_equal(vector[:1024],2)
        np.testing.assert_array_equal(vector[1024:],1)
        for length in (0,4):
            with self.assertRaises(ValueError):pool_valid(states,length,np)

    def test_legacy_dispatch_is_identical_and_ecapa_identity_scope_restores(self):
        original=features._identity
        with patch.object(features,'build_features',return_value=('fixture','ids')) as build:
            self.assertEqual(feature_dispatch.build_features([], 'mfcc','fixture'),('fixture','ids'))
            build.assert_called_once_with([],'mfcc','fixture')
        def fake(records,name,cache):
            current=features._identity('ecapa')
            self.assertIn('speechbrain',current['optional_versions'])
            self.assertIn('torchaudio',current['optional_versions'])
            self.assertEqual(len(current['feature_dispatch_sha256']),64)
            raise RuntimeError('fixture')
        with patch.object(features,'_identity',return_value={'feature':'ecapa'}) as old,patch.object(features,'build_features',side_effect=fake):
            with self.assertRaises(RuntimeError):feature_dispatch.build_features([], 'ecapa','fixture')
            self.assertIs(features._identity,old)
        self.assertIs(features._identity,original)

    def test_refs_and_wrong_pins_rejected_before_worker(self):
        with patch.object(mlx_features,'identity',side_effect=AssertionError('must reject before runtime')):
            for key in ('label','text','speaker_id','english','region'):
                with self.assertRaises(ValueError):mlx_features.build_qwen_features([{'id':'x','path':'x',key:'forbidden'}],'unused')
        for value in ('main','a'*40):
            with self.assertRaises(ValueError):mlx_features.validate_pin({mlx_features.MODEL_ID:value})
        for duration in (0,30,1.5):
            with self.assertRaises(ValueError):mlx_features.identity(duration)
        with self.assertRaises(ValueError):inference._pinning({'feature_revisions':{}},'qwen_encoder',True)
        pins={mlx_features.MODEL_ID:mlx_features.PIN}
        self.assertEqual(inference._pinning({'feature_revisions':pins},'qwen_encoder',False)[0],pins)

    def test_dispatch_preserves_frozen_pin_map_and_primary_method_count(self):
        pins={mlx_features.MODEL_ID:mlx_features.PIN}
        with patch.dict(features.MODEL_REVISIONS,pins,clear=True),patch.object(mlx_features,'build_qwen_features',return_value=('matrix','ids')) as build:
            self.assertEqual(feature_dispatch.build_features([],'qwen_encoder','cache'),('matrix','ids'))
            self.assertEqual(build.call_args.kwargs['revisions'],pins)
        self.assertEqual(len(PRIMARY_METHOD_IDS),30)
        self.assertIn('D37',SUPPLEMENTAL_METHOD_IDS)
        self.assertEqual(METHODS['D37']['feature'],'qwen_encoder')
        estimator=make_estimator('D37',2,42)
        self.assertEqual(estimator.kind,'logistic')

    def fixture(self,directory):
        root=Path(directory);audit=root/'audit.json';audit.write_text(json.dumps({'files':[]}))
        records=[]
        for index in range(2):
            path=root/f'original-{index}.wav';path.write_bytes(bytes([index]))
            records.append(dict(id=f'fixture-{index}',path=str(path),duration=1))
        return root,audit,records

    def execute(self,job_path,venv,timeout):
        job=json.loads(Path(job_path).read_text())
        completed=[]
        for index,row in enumerate(job['records']):
            self.assertEqual(set(row),{'id','waveform','output'})
            wave=np.load(row['waveform'],allow_pickle=False)
            self.assertEqual(wave.dtype,np.float32)
            np.save(row['output'],np.full(2048,index+1,np.float32),allow_pickle=False)
            completed.append(dict(id=row['id'],output=row['output'],valid_tokens=13))
        Path(job['result']).write_text(json.dumps(dict(status='completed',completed=completed,model_load_seconds=.5,
            inference_seconds=1.,processed_audio_seconds=float(len(completed)),metal_peak_allocated_bytes=123)))
        return dict(exit_code=0,reason=None)

    def test_worker_outputs_cache_and_order_without_reimporting_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root,audit,records=self.fixture(directory)
            with patch.object(mlx_features,'identity',return_value={'feature':'qwen_encoder','runtime_descriptor':{}}), \
                 patch.object(mlx_features,'settings',return_value=(root,root,audit)), \
                 patch.object(features,'_audio',return_value=np.zeros(16000,np.float32)), \
                 patch.object(mlx_features,'_execute',side_effect=self.execute) as execute:
                matrix,ids=mlx_features.build_qwen_features(records,root/'cache')
                self.assertEqual(ids,[r['id'] for r in records]);self.assertEqual(matrix.shape,(2,2048))
                np.testing.assert_array_equal(matrix[:,0],[1,2])
                reversed_matrix,reversed_ids=mlx_features.build_qwen_features(records[::-1],root/'cache')
                np.testing.assert_array_equal(reversed_matrix[:,0],[2,1]);self.assertEqual(reversed_ids,ids[::-1])
                self.assertEqual(execute.call_count,1)
            events=[json.loads(line) for line in (root/'cache/events.jsonl').read_text().splitlines()]
            self.assertEqual((events[0]['computed'],events[1]['computed'],events[1]['cache_hits']),(2,0,2))

    def test_timeout_keeps_completed_cache_and_fails_instead_of_partial_score(self):
        def timeout(job_path,venv,timeout):
            job=json.loads(Path(job_path).read_text());job['records']=job['records'][:1]
            Path(job_path).write_text(json.dumps(job));self.execute(job_path,venv,timeout)
            return dict(exit_code=-9,reason='wall_time_limit')
        with tempfile.TemporaryDirectory() as directory:
            root,audit,records=self.fixture(directory)
            with patch.object(mlx_features,'identity',return_value={'feature':'qwen_encoder','runtime_descriptor':{}}), \
                 patch.object(mlx_features,'settings',return_value=(root,root,audit)), \
                 patch.object(features,'_audio',return_value=np.zeros(16000,np.float32)), \
                 patch.object(mlx_features,'_execute',side_effect=timeout):
                with self.assertRaises(TimeoutError):mlx_features.build_qwen_features(records,root/'cache')
            self.assertEqual(len(list((root/'cache').glob('*.npz'))),1)
            event=json.loads((root/'cache/events.jsonl').read_text().splitlines()[-1])
            self.assertEqual(event['status'],'failed');self.assertEqual(event['computed'],1)


if __name__=='__main__':unittest.main()
