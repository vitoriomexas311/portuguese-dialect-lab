"""Synthetic data only: batched reference isolation, resource proof and item completeness."""
import copy
import tempfile
import unittest
from unittest.mock import Mock,patch

from ptdialect import english_batch_runtime as batch


class BatchControls(unittest.TestCase):
    def rows(self,n=2):
        return [dict(id=str(i),path='/private/'+str(i)+'.wav',duration=4,audio_sha256='audio'+str(i),
                     text='SECRET PT REF',english='SECRET EN REF',label='SECRET DIALECT',speaker_id=str(i)) for i in range(n)]

    def test_qwen_one_batch_sees_only_audio_whitelist_and_preserves_empty_capped_outputs(self):
        rows=self.rows();identity={'model_id':'Qwen/Qwen3-ASR-0.6B','model_revision':'a'*40}
        result=dict(status='completed',identity=identity,cached_clips=0,completed_clips=2,
            worker_guard={'exit_code':0,'reason':None},worker_progress={'status':'completed','metal_peak_allocated_bytes':1},
            predictions=[{'id':'0','text':'','finish_reason':'length','truncated':True},
                         {'id':'1','text':'machine','finish_reason':'stop','truncated':False}])
        with patch.object(batch.qwen_asr,'transcribe_batch',return_value=result) as speech:
            text,metadata=batch.speech_batch(rows,{'backend':'mlx-qwen3-asr'},{'identity':identity},'private')
            self.assertEqual(text,['','machine']);self.assertEqual(metadata['truncated_count'],1)
            clean=speech.call_args.args[0]
            self.assertTrue(all(set(r)=={'id','path','duration'} for r in clean));self.assertEqual(speech.call_count,1)
        changed=copy.deepcopy(result);changed['worker_progress']['metal_peak_allocated_bytes']=0
        with patch.object(batch.qwen_asr,'transcribe_batch',return_value=changed):
            with self.assertRaisesRegex(RuntimeError,'actual-Metal'):
                batch.speech_batch(rows,{'backend':'mlx-qwen3-asr'},{'identity':identity},'private')

    def adapter(self):
        adapter=Mock(identity={'model':{'repository':'model','revision':'a'*40,'files':[]},'fixed':'runtime'})
        pins=batch.selected_runtime.mt_pins(adapter.identity)
        expected={'identity':adapter.identity,'pins':pins}
        return adapter,expected

    def test_mlx100_uses_two_serial50_batches_of_machine_strings_no_references(self):
        rows=self.rows(100);adapter,expected=self.adapter()
        def translate(texts):
            self.assertEqual(len(texts),50);self.assertTrue(all(t.startswith('machine ') for t in texts))
            return {'translations':['']*50,'metadata':{'worker':{'status':'completed','completed':50,'expected':50,
                    'model_loaded':True,'reached_token_cap_count':1,'empty_generated_count':50}}}
        adapter.translate_batch.side_effect=translate
        with patch.object(batch.selected_runtime,'create_selected_mt',return_value=adapter):
            texts,metadata=batch.english_batch(rows,['machine '+str(i) for i in range(100)],
                                               {'type':'mlx_text_mt'},expected,'private')
        self.assertEqual(texts,['']*100);self.assertEqual(metadata['model_loads'],2)
        self.assertEqual(metadata['reached_token_cap_count'],2);self.assertEqual(adapter.translate_batch.call_count,2)
        adapter.close.assert_called_once()

    def test_second_partial_batch_cannot_return_full100_output(self):
        rows=self.rows(100);adapter,expected=self.adapter()
        good={'translations':['one']*50,'metadata':{'worker':{'status':'completed','completed':50,'expected':50}}}
        bad={'translations':['partial']*49,'metadata':{'worker':{'status':'failed','completed':49,'expected':50}}}
        adapter.translate_batch.side_effect=[good,bad]
        with patch.object(batch.selected_runtime,'create_selected_mt',return_value=adapter):
            with self.assertRaisesRegex(ValueError,'Incomplete'):
                batch.english_batch(rows,['machine']*100,{'type':'mlx_text_mt'},expected,'private')
        adapter.close.assert_called_once()

    def test_live_mt_preflight_uses_isolated_stdlib_guard_not_generation(self):
        identity={'environment_identity':{'environment':'/private/mlx-mt','packages':[]}}
        with patch.object(batch.subprocess,'run',return_value=Mock(stdout='environment_verified\n')) as process:
            batch.verify_mlx_environment(identity)
        args=process.call_args.args[0]
        self.assertEqual(args[0],'/private/mlx-mt/bin/python');self.assertIn('-I',args)
        self.assertIn('validate_environment',args[3]);self.assertNotIn('run_job(',args[3])
        self.assertEqual(process.call_args.kwargs['timeout'],60)
        self.assertEqual(process.call_args.kwargs['env']['HF_HUB_OFFLINE'],'1')

    def test_unknown_or_conditioned_recipe_is_rejected_before_runtime(self):
        with self.assertRaisesRegex(ValueError,'prompt-NONE'):
            batch.canonical_recipe({'prompt':'oracle dialect'})
        with self.assertRaisesRegex(ValueError,'routing'):
            batch.canonical_recipe({'dialect_conditioning':{'validated':True}})


if __name__=='__main__':unittest.main()
