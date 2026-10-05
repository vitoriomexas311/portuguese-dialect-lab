import unittest
from unittest.mock import Mock, patch
from ptdialect.asr_study import asr_metrics, _prompt_groups, frozen_runtime


class ASRStudyControls(unittest.TestCase):
    def test_speaker_then_label_macro_not_long_speaker_dominance(self):
        rows = [dict(id=str(i), speaker_id='many', label='A', task='transcribe', reference_pt='ola mundo', prediction='ola mundo') for i in range(10)]
        rows += [dict(id='other', speaker_id='one', label='B', task='transcribe', reference_pt='ola mundo', prediction='')]
        metrics = asr_metrics(rows)
        self.assertAlmostEqual(metrics['speaker_then_label_macro_normalized_wer'], .5)
        self.assertAlmostEqual(metrics['corpus']['normalized_wer'], 1/11)

    def test_predicted_condition_cannot_fall_back_to_reference_labels(self):
        with self.assertRaises(ValueError):
            _prompt_groups([dict(id='x', label='A')], 'predicted', {}, {'A': 'source prompt'})

    def test_unsupported_prediction_is_explicit_generic(self):
        groups = _prompt_groups([dict(id='x', label='A')], 'predicted', {'x': 'unsupported'}, {'A': 'source prompt'})
        self.assertEqual(list(groups), [None])

    def test_direct_translation_is_not_scored_as_portuguese_asr(self):
        result = asr_metrics([dict(task='translate', reference_pt='fonte', prediction='output')])
        self.assertEqual(result['status'], 'unmeasured')

    def test_punctuation_only_reference_cannot_emit_nan_metric(self):
        result = asr_metrics([dict(id='x', speaker_id='s', label='A', task='transcribe',
                                   reference_pt='...', prediction='fala')])
        self.assertEqual(result['status'], 'unmeasured')

    def test_frozen_test_sampling_and_runtime_build_are_exact(self):
        build = {'binary_sha256': 'b'*64, 'library_sha256': {'lib': 'c'*64}}
        selection = {'test_recipe': dict(beam_size=5, maximum_per_label=10000,
                                         minimum_clip_seconds=3, maximum_clip_seconds=10),
                     'native_candidates': {'whisper.cpp:small': dict(backend='whisper.cpp', model='small',
                            device='metal', beam_size=5, pins={'fixture': 'pin'})},
                     'native_builds': {'whisper.cpp': build},
                     'translation_revisions': {'Helsinki-NLP/opus-mt-ROMANCE-en': 'a'*40}}
        adapter = Mock(identity={'runtime': build})
        args = dict(backend='whisper.cpp', model='small', task='transcribe', translator='opusmt',
                    beam_size=5, limit_per_label=10000)
        with patch('ptdialect.native_adapters.create_native_adapter', return_value=adapter) as factory:
            identity, pin = frozen_runtime(selection, **args)
            self.assertEqual(pin, 'a'*40)
            adapter.close.assert_called_once()
            factory.reset_mock()
            with self.assertRaises(ValueError):
                frozen_runtime(selection, **dict(args, limit_per_label=50))
            factory.assert_not_called()
            selection['native_builds']['whisper.cpp'] = dict(build, binary_sha256='different')
            with self.assertRaises(ValueError):
                frozen_runtime(selection, **args)


if __name__ == '__main__':
    unittest.main()
