from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from ptdialect import composite_pipeline as composite
from ptdialect.io import write_json


class CompositeControls(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        previous=Path.cwd();os.chdir(self.temporary.name);self.addCleanup(os.chdir,previous)
        Path('.artifacts').mkdir();self.artifact='.artifacts/chosen.joblib';Path(self.artifact).write_bytes(b'synthetic trusted artifact; never loaded')
        self.artifact_sha=composite.sha(self.artifact)
        self.report='results/detector.json';write_json(self.report,{'source':'synthetic fixture'})
        for name in ('asr-policy','english-selection','english-dev'):write_json('results/'+name+'.json',{'source':name})
        def candidate(model):return dict(backend='whisper.cpp',model=model,device='metal',beam_size=5,
            pins={'model_id':'ggerganov/whisper.cpp','revision':'a'*40,'source_revision':'b'*40,'sha256':'c'*64})
        self.plan=dict(global_model='small',prompt_model='medium',routes={'pt-BR':'medium','pt-PT':'small'},
            cohort={'evaluation_digest':composite.conditional.NATIONAL_DEV_DIGEST},wrong_label_order=['pt-BR','pt-PT'],
            runtime={m:{'candidate':candidate(m)} for m in ('small','medium')},prompts={})
        self.context=dict(plan=self.plan,policy=dict(selected_policy='generic',metrics={'generic':{'status':'measured','clips':2,'speaker_then_label_macro_normalized_wer':.25}}),
            detector_binding={'detector_artifact':self.artifact,'detector_artifact_sha256':self.artifact_sha,'calibration_identity':{'full':'dev'},'detection_test_evidence':{}},
            asr_policy_file='results/asr-policy.json',english_selection_file='results/english-selection.json',
            english=dict(english={'type':'text_mt','name':'opusmt','model_id':'Helsinki-NLP/opus-mt-ROMANCE-en','revision':'e'*40},
                selected_report={'translation_metrics':{'n':50,'chrf_plus_plus':41.}},
                selection={'dev_reports':{'selected':{'path':'results/english-dev.json'}}},selected_key='selected'))

    def read(self,path):return json.loads(Path(path).read_text())

    def scope(self):
        stack=ExitStack()
        stack.enter_context(patch.object(composite,'read_committed_json',side_effect=self.read))
        stack.enter_context(patch.object(composite,'build_context',return_value=self.context))
        stack.enter_context(patch.object(composite,'context_paths',return_value=['results/asr-policy.json','results/english-selection.json','results/english-dev.json']))
        stack.enter_context(patch.object(composite,'sources',return_value={'exporter':'source-bound'}))
        stack.enter_context(patch.object(composite,'revision',return_value='synthetic-fixture'))
        stack.enter_context(patch.object(composite,'NATIONAL_DETECTOR_SHA',self.artifact_sha))
        stack.enter_context(patch.object(composite,'NATIONAL_DETECTOR_REPORT',self.report))
        stack.enter_context(patch.object(composite.speech,'snapshot',return_value={'speech':'identity'}))
        stack.enter_context(patch.object(composite.batch,'english_snapshot',return_value={'english':'identity'}))
        stack.enter_context(patch.object(composite.conditional,'read_bound',side_effect=lambda item:self.read(item['path'])))
        return stack

    def test_export_verifies_existing_loader_and_portable_relative_evidence(self):
        with self.scope():
            result=composite.export('results/asr-policy.json','results/english-selection.json','results/pipeline')
            loaded,_=composite.verify('results/pipeline/policy.json')
            shutil.copytree('results/pipeline','results/relocated')
            relocated=composite.pipeline_policy.load_policy('results/relocated/policy.json')
        self.assertEqual(result['validation_evidence'],list(composite.WRAPPERS))
        self.assertEqual(loaded['detector_binding']['artifact_sha256'],self.artifact_sha)
        self.assertEqual(relocated['english'],result['english'])
        self.assertFalse(result['dialect_conditioning']['validated'])

    def test_rehashed_fake_wrapper_metrics_are_rejected_against_actual_dev_source(self):
        with self.scope():
            composite.export('results/asr-policy.json','results/english-selection.json','results/pipeline')
            wrapper=Path('results/pipeline/evidence/english-dev.json');value=self.read(wrapper)
            value['translation_metrics']['chrf_plus_plus']=99.;write_json(wrapper,value)
            path=Path('results/pipeline/policy.json');policy=self.read(path)
            policy['export_binding']['derived_evidence']['evidence/english-dev.json']=composite.sha(wrapper);write_json(path,policy)
            with self.assertRaisesRegex(ValueError,'wrapper changed'):composite.verify(path)

    def test_modified_copied_source_sha_cannot_verify(self):
        with self.scope():
            composite.export('results/asr-policy.json','results/english-selection.json','results/pipeline')
            policy=self.read('results/pipeline/policy.json');item=policy['export_binding']['public_metadata'][0]
            Path('results/pipeline',item['copy']).write_text('{}')
            with self.assertRaisesRegex(ValueError,'SHA mismatch'):composite.verify('results/pipeline/policy.json')

    def test_predicted_route_and_prompt_preserve_global_unknown_fallback(self):
        for kind in ('predicted_route','predicted_prompt'):
            self.context['policy']['selected_policy']=kind
            with patch.object(composite.controller,'verify_bound',return_value={'pt-BR':'Brazil hint','pt-PT':'Portugal hint'}):
                value=composite.derived_policy(self.context)
            value['_verified_development_runs']=['verified DEV']
            candidate,prompt,_=composite.pipeline_policy.select_asr(value,None)
            self.assertEqual(candidate,self.plan['runtime']['small']['candidate']);self.assertIsNone(prompt)
            candidate,prompt,_=composite.pipeline_policy.select_asr(value,'pt-BR')
            self.assertEqual(candidate,self.plan['runtime']['medium']['candidate'])
            self.assertEqual(prompt,'Brazil hint' if kind=='predicted_prompt' else None)

    def test_checked_infer_uses_only_stored_detector_and_preserves_full_65s_result(self):
        policy=composite.derived_policy(self.context)
        result=dict(status='completed',detector={'artifact_sha256':self.artifact_sha},
            chunks=[{'start':0,'end':30},{'start':30,'end':60},{'start':60,'end':65}])
        Path('policy.json').write_text('{}')
        with patch.object(composite,'verify',return_value=(policy,self.context)),patch.object(composite,'NATIONAL_DETECTOR_SHA',self.artifact_sha),\
             patch.object(composite,'sources',return_value={}),patch('ptdialect.inference.run',return_value=result) as inference:
            output=composite.infer('policy.json','private65.wav','.artifacts/result.json',allocated_model=True)
        self.assertEqual(inference.call_args.args,('private65.wav',self.artifact,'.artifacts/result.json'))
        self.assertEqual(inference.call_args.kwargs,dict(pipeline_policy='policy.json',translator=None,threshold=None,allow_unpinned=False,device='cpu'))
        self.assertEqual(output['chunks'][-1]['end'],65);self.assertEqual(output['status'],'completed')

    def test_changed_detector_or_missing_allocation_stops_before_existing_inference(self):
        with patch.object(composite,'verify') as verify:
            with self.assertRaisesRegex(ValueError,'allocation'):composite.infer('policy','audio','out')
            verify.assert_not_called()
        policy=composite.derived_policy(self.context);Path(self.artifact).write_bytes(b'changed')
        with patch.object(composite,'verify',return_value=(policy,self.context)),patch.object(composite,'NATIONAL_DETECTOR_SHA',self.artifact_sha),\
             patch('ptdialect.inference.run') as inference:
            with self.assertRaisesRegex(ValueError,'detector changed'):
                composite.infer('policy','audio','out',allocated_model=True)
            inference.assert_not_called()

    def test_test_report_cannot_replace_actual_english_development_selection(self):
        canonical=dict(status='completed',evaluation_split='test',seed=42,condition_seconds=10,method_id='D38',
            labels=['pt-BR','pt-PT'],model_artifact_sha256=self.artifact_sha,calibration_identity={'full':'dev'})
        with patch.object(composite.speech,'resolve',return_value=self.context),\
             patch.object(composite,'read_committed_json',side_effect=[canonical,{'schema':'actual-conditional-english-test-v1'}]),\
             patch.object(composite.controller,'verify_bound',return_value=canonical),\
             patch.object(composite,'NATIONAL_DETECTOR_SHA',self.artifact_sha),\
             patch.object(composite,'NATIONAL_DETECTOR_REPORT',self.report):
            with self.assertRaisesRegex(ValueError,'never a TEST report'):
                composite.build_context('asr-policy','english-test')

    def test_generic_english_cannot_validate_a_conditional_policy(self):
        self.context['policy']['selected_policy']='predicted_route'
        with patch.object(composite.seal,'gate',return_value={}):
            with self.assertRaisesRegex(ValueError,'cannot validate a conditional'):
                composite.generic_english('generic-selection',self.context,'asr-policy')

    def test_public_export_and_infer_isolate_children_and_restore_poisoned_caller(self):
        def context(*args):
            self.assertNotIn('PYTHONPATH',os.environ);self.assertNotIn('PYTHONHOME',os.environ)
            return self.context
        with self.scope(),patch.dict(os.environ,{'PYTHONPATH':'poison-project-src','PYTHONHOME':'poison-home'}),\
             patch.object(composite,'build_context',side_effect=context):
            value=composite.export('results/asr-policy.json','results/english-selection.json','results/clean-environment')
            composite.verify('results/clean-environment/policy.json')
            self.assertEqual(os.environ['PYTHONPATH'],'poison-project-src');self.assertEqual(os.environ['PYTHONHOME'],'poison-home')
            def run(*args,**kwargs):
                self.assertNotIn('PYTHONPATH',os.environ);self.assertNotIn('PYTHONHOME',os.environ)
                return {'status':'completed','detector':{'artifact_sha256':self.artifact_sha},'chunks':[]}
            with patch.object(composite,'verify',return_value=(value,self.context)),patch('ptdialect.inference.run',side_effect=run):
                composite.infer('results/clean-environment/policy.json','audio','.artifacts/env-clean.json',allocated_model=True)
            self.assertEqual(os.environ['PYTHONPATH'],'poison-project-src');self.assertEqual(os.environ['PYTHONHOME'],'poison-home')


if __name__=='__main__':unittest.main()
