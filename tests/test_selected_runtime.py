"""Selected-runtime identity and actual-worker proof controls; no neural models."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from ptdialect.selected_runtime import (ASR_BACKEND,ASR_MODEL,MT_MODEL,SelectedQwenASR,
    asr_pins,mt_pins,validate_typed_pins,create_selected_mt)


def identity():
    return dict(model_id='Qwen/Qwen3-ASR-0.6B',model_revision='a'*40,
        weight_sha256='b'*64,source_tree_sha256='c'*64,device='mlx-metal')


class SelectedRuntimeControls(unittest.TestCase):
    def candidate(self,ident):
        return dict(backend=ASR_BACKEND,model=ASR_MODEL,task='transcribe',device='mlx-metal',pins=asr_pins(ident))

    def test_wheel_sha256_is_not_a_fabricated_git_revision(self):
        pins=asr_pins(identity());self.assertEqual(validate_typed_pins(pins,kind='asr'),pins)
        for key in ('runtime_source_tree_sha256','runtime_identity_sha256','adapter_source_sha256'):
            changed=dict(pins);changed[key]='a'*40
            with self.subTest(key=key),self.assertRaises(ValueError):validate_typed_pins(changed,kind='asr')
        changed=dict(pins,source_revision='a'*40)
        with self.assertRaises(ValueError):validate_typed_pins(changed,kind='asr')

    def test_actual_identity_drift_blocks_before_worker_and_prompt_is_unsupported(self):
        ident=identity();candidate=self.candidate(ident)
        with patch('ptdialect.qwen_asr.identity',return_value=dict(ident,weight_sha256='d'*64)),patch('ptdialect.qwen_asr.transcribe_batch') as work:
            with self.assertRaisesRegex(ValueError,'identity changed'):SelectedQwenASR(candidate)
            work.assert_not_called()
        with patch('ptdialect.qwen_asr.identity',return_value=ident):adapter=SelectedQwenASR(candidate)
        with patch('ptdialect.qwen_asr.transcribe_batch') as work:
            with self.assertRaisesRegex(ValueError,'prompt API'):adapter.transcribe(np.ones(1600,np.float32),prompt='dialect')
            with self.assertRaisesRegex(ValueError,'400 samples'):adapter.transcribe(np.ones(399,np.float32))
            adapter.close()
            with self.assertRaisesRegex(RuntimeError,'closed'):adapter.transcribe(np.ones(1600,np.float32))
            work.assert_not_called()

    def test_only_complete_pinned_actual_metal_result_can_return_even_empty_text(self):
        ident=identity()
        with patch('ptdialect.qwen_asr.identity',return_value=ident):adapter=SelectedQwenASR(self.candidate(ident))
        result=dict(status='completed',identity=ident,cached_clips=0,completed_clips=1,
            worker_guard=dict(exit_code=0,reason=None),worker_progress=dict(status='completed',metal_peak_allocated_bytes=123),
            predictions=[dict(id='chunk',text='',finish_reason='length',truncated=True)])
        with tempfile.TemporaryDirectory() as folder:
            adapter.root=Path(folder)
            with patch('ptdialect.qwen_asr.transcribe_batch',return_value=result) as work:
                self.assertEqual(adapter.transcribe(np.ones(1600,np.float32)),'')
                self.assertTrue(adapter.last_call_metadata['truncated'])
                self.assertEqual(adapter.last_call_metadata['finish_reason'],'length')
                records=work.call_args.args[0]
                self.assertEqual(set(records[0]),{'id','path','duration'})
                self.assertAlmostEqual(records[0]['duration'],.1)
            for replacement in ({'cached_clips':1},{'worker_guard':{'exit_code':-9}},
                                {'worker_progress':{'status':'completed','metal_peak_allocated_bytes':0}},
                                {'identity':dict(ident,device='cpu')}):
                broken=copy.deepcopy(result);broken.update(replacement)
                with self.subTest(replacement=replacement),patch('ptdialect.qwen_asr.transcribe_batch',return_value=broken):
                    with self.assertRaisesRegex(RuntimeError,'actual-Metal'):adapter.transcribe(np.ones(1600,np.float32))

    def test_mt_identity_ignores_observed_seconds_but_binds_prompt_and_assets(self):
        ident=dict(model=dict(repository=MT_MODEL,revision='a'*40,files=[{'sha256':'b'*64}]),
            system_prompt='fixed',validation_seconds=.1,load_seconds=None,decode={'max_new_tokens':256})
        expected=mt_pins(ident)
        self.assertEqual(mt_pins(dict(ident,validation_seconds=12.,load_seconds=3.)),expected)
        spec=dict(type='mlx_text_mt',model_id=MT_MODEL,pins=expected)
        class Adapter:
            identity=dict(ident,validation_seconds=4.)
            closed=False
            def close(self):self.closed=True
        good=Adapter()
        with patch('ptdialect.mlx_mt.MLXTranslationAdapter',return_value=good):
            self.assertIs(create_selected_mt(spec),good)
        broken=Adapter();broken.identity=dict(ident,system_prompt='different')
        with patch('ptdialect.mlx_mt.MLXTranslationAdapter',return_value=broken):
            with self.assertRaisesRegex(ValueError,'identity changed'):create_selected_mt(spec)
        self.assertTrue(broken.closed)


if __name__=='__main__':unittest.main()
