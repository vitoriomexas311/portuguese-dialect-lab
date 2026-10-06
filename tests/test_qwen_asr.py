"""Generic ASR isolation/quality controls use dummy sessions and fake workers only."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import soundfile as sf
from ptdialect import features,qwen_asr,qwen_asr_study
from ptdialect.mlx_asr_runtime import transcribe_independent


class QwenAsrControls(unittest.TestCase):
    def test_independent_calls_have_no_dialect_or_previous_transcript_context(self):
        calls=[]
        session=SimpleNamespace(transcribe=lambda audio,**kwargs:calls.append((audio,kwargs)))
        for value in (1,2):transcribe_independent(session,np.full(16000,value,np.float32))
        self.assertEqual(len(calls),2)
        for audio,kwargs in calls:
            self.assertEqual(audio[1],16000)
            self.assertEqual(kwargs['context'],'')
            self.assertEqual(kwargs['language'],'Portuguese')
            self.assertEqual(kwargs['max_new_tokens'],256)
            self.assertFalse(kwargs['return_timestamps'])
            self.assertFalse(kwargs['diarize'])

    def test_labels_refs_test_mode_and_oversized_inputs_rejected(self):
        with patch.object(qwen_asr,'identity',side_effect=AssertionError('no runtime inspection')):
            for key in ('label','text','speaker_id','dialect','english'):
                with self.assertRaises(ValueError):qwen_asr.transcribe_batch([dict(id='x',path='x',duration=3,**{key:'forbidden'})],'unused')
            with self.assertRaises(ValueError):qwen_asr.transcribe_batch([dict(id='x',path='x',duration=31)],'unused')
        with self.assertRaises(ValueError):qwen_asr_study.run('unused',mode='test')
        original=features.MAX_SECONDS
        with tempfile.TemporaryDirectory() as directory:
            audio=Path(directory)/'thirty-one.wav';sf.write(audio,np.zeros(31*16000,np.float32),16000)
            with self.assertRaisesRegex(ValueError,'Actual ASR segment'):
                qwen_asr.canonical_waveform(dict(id='x',path=str(audio),duration=1))
        self.assertEqual(features.MAX_SECONDS,original)

    def test_persistent_batch_cache_and_private_partial_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);audio=root/'source.wav';audio.write_bytes(b'fixture')
            audit=root/'audit.json';audit.write_text(json.dumps({'files':[]}))
            records=[dict(id='a',path=str(audio),duration=3),dict(id='b',path=str(audio),duration=3)]
            def execute(job_path,venv,timeout):
                job=json.loads(Path(job_path).read_text())
                for item in job['records']:
                    self.assertEqual(set(item),{'id','waveform','output'})
                    Path(item['output']).write_text(json.dumps(dict(id=item['id'],text='machine hypothesis',language='Portuguese',
                        finish_reason='eos',truncated=False,chunks=[],audio_seconds=3,inference_seconds=.1)))
                Path(job['result']).write_text(json.dumps(dict(status='completed',completed=[dict(id=r['id'],output=r['output']) for r in job['records']])))
                return dict(exit_code=0,reason=None)
            with patch.object(qwen_asr,'identity',return_value={'runtime':{},'model_revision':'fixture'}), \
                 patch.object(qwen_asr,'settings',return_value=(root,root,audit)), \
                 patch.object(qwen_asr,'canonical_waveform',return_value=np.zeros(48000,np.float32)), \
                 patch.object(qwen_asr,'_execute',side_effect=execute) as worker:
                first=qwen_asr.transcribe_batch(records,root/'batch')
                second=qwen_asr.transcribe_batch(records[::-1],root/'batch')
            self.assertEqual(worker.call_count,1)
            self.assertEqual(first['status'],'completed')
            self.assertEqual([r['id'] for r in second['predictions']],['b','a'])
            self.assertEqual(second['cached_clips'],2)
            self.assertEqual(second['computed_clips'],0)
            self.assertTrue((root/'batch/progress.json').exists())

    def test_matched_dev_metrics_only_after_complete_batch_and_no_public_transcript(self):
        rows=[dict(id=f'{part}-{label}',path='unused',duration=3,speaker_id=f'{part}-{label}',recording_id=f'{part}-{label}',
                   label=label,split=part,text='olá mundo',dataset='fixture') for part in ('train','dev','test') for label in ('A','B')]
        def batch(records,directory,timeout):
            self.assertEqual({r['id'] for r in records},{'dev-A','dev-B'})
            self.assertTrue(all(set(r)<={'id','path','duration','start','end'} for r in records))
            predictions=[dict(id=r['id'],text='olá mundo',audio_seconds=3,finish_reason='eos',truncated=False,language='Portuguese') for r in records]
            return dict(status='completed',identity={'source_tree_sha256':'f'*64},predictions=predictions,
                        requested_clips=2,completed_clips=2,cached_clips=0,computed_clips=2)
        with tempfile.TemporaryDirectory() as directory,patch.object(qwen_asr_study,'read_jsonl',return_value=rows),patch.object(qwen_asr_study,'transcribe_batch',side_effect=batch):
            report,path=qwen_asr_study.run('fixture',mode='dev',output_root=Path(directory)/'private',evidence_root=Path(directory)/'public')
            self.assertEqual(report['status'],'completed')
            self.assertEqual(report['asr_metrics']['speaker_then_label_macro_normalized_wer'],0)
            self.assertNotIn('olá mundo',path.read_text())
            self.assertTrue((Path(report['private_output'])/'predictions.jsonl').exists())
            with patch.object(qwen_asr_study,'transcribe_batch',return_value=dict(status='timed_out',identity={},predictions=[],
                    requested_clips=2,completed_clips=0,cached_clips=0,computed_clips=0,error='fixture')):
                failed,_=qwen_asr_study.run('fixture',mode='dev',output_root=Path(directory)/'failed',evidence_root=Path(directory)/'public')
            self.assertEqual(failed['status'],'timed_out')
            self.assertEqual(failed['asr_metrics']['status'],'unmeasured')


if __name__=='__main__':unittest.main()
