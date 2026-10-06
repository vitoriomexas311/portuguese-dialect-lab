"""Model-free controls: no unproved GPU quality score or mutable translation pin."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from ptdialect import asr_study

ROW = dict(id='one', dataset='fixture', recording_id='rec', speaker_id='speaker', label='A',
           split='dev', duration=4, text='ola mundo', path='/private/mock.wav')
SHA = 'a' * 40


class NativeStudyGuards(unittest.TestCase):
    def test_unverified_metal_is_failed_before_quality_or_translation(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(asr_study, 'read_jsonl', return_value=[ROW]), \
             patch.object(asr_study, 'transcribe_batch', return_value=dict(status='completed', metal_acceleration_claim=False)), \
             patch.object(asr_study, 'asr_metrics') as scoring, patch.object(asr_study, 'TranslationAdapter') as translation:
            result = asr_study.run('fixture', output_root=Path(tmp)/'private', evidence_root=Path(tmp)/'public')
            self.assertEqual(result['status'], 'failed')
            self.assertIn('Metal', result['error'])
            self.assertFalse(result['native'][0]['metal_acceleration_claim'])
            scoring.assert_not_called()
            translation.assert_not_called()

    def test_translation_revision_requires_translator_and_full_sha_before_read(self):
        with patch.object(asr_study, 'read_jsonl') as read:
            for kwargs in [dict(translator_revision=SHA), dict(translator='opusmt', translator_revision='main')]:
                with self.assertRaisesRegex(ValueError, 'immutable'):
                    asr_study.run('fixture', **kwargs)
            read.assert_not_called()

    def test_dev_pin_is_forwarded_and_actual_mismatch_fails_then_closes(self):
        native = dict(status='completed', metal_acceleration_claim=True, subprocess_wall_seconds=1,
                      predictions=[dict(text='ola mundo')])
        mt = Mock(identity={'model_id': 'Helsinki-NLP/opus-mt-ROMANCE-en', 'revision': 'b'*40})
        with tempfile.TemporaryDirectory() as tmp, patch.object(asr_study, 'read_jsonl', return_value=[ROW]), \
             patch.object(asr_study, 'transcribe_batch', return_value=native), \
             patch.object(asr_study, 'TranslationAdapter', return_value=mt) as factory, \
             patch.object(asr_study, 'asr_metrics') as scoring:
            result = asr_study.run('fixture', translator='opusmt', translator_revision=SHA,
                                  output_root=Path(tmp)/'private', evidence_root=Path(tmp)/'public')
            factory.assert_called_once_with('opusmt', device='cpu', revision=SHA)
            self.assertEqual(result['status'], 'failed')
            self.assertEqual(result['translator_revision_requested'], SHA)
            self.assertEqual(result['translator_revision_actual'], 'b'*40)
            scoring.assert_not_called()
            mt.translate.assert_not_called()
            mt.close.assert_called_once()

    def test_sealed_override_cannot_change_frozen_pin_before_decode(self):
        recipe = dict(model='small', task='transcribe', condition='generic', translator='opusmt', backend='whisper.cpp')
        rows = [dict(ROW, split='test')]
        selection = dict(frozen=True, allowed_native_runs=[recipe],
                         benchmark_identity=asr_study.benchmark_identity(rows), study_identity=asr_study.study_identity(rows))
        with tempfile.TemporaryDirectory() as tmp:
            selection_file = Path(tmp)/'selection.json'; selection_file.write_text('{}')
            with patch.object(asr_study, 'read_jsonl', return_value=rows), \
                 patch.object(asr_study, 'read_committed_json', return_value=selection), \
                 patch.object(asr_study, 'frozen_runtime', return_value=({}, SHA)), \
                 patch.object(asr_study, 'transcribe_batch') as native, \
                 patch.object(asr_study, 'TranslationAdapter') as translation:
                with self.assertRaisesRegex(ValueError, 'frozen'):
                    asr_study.run('fixture', split='test', translator='opusmt', translator_revision='b'*40,
                                  selection_file=selection_file)
                native.assert_not_called()
                translation.assert_not_called()


if __name__ == '__main__':
    unittest.main()
