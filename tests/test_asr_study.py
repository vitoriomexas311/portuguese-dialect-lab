import unittest
from ptdialect.asr_study import asr_metrics, _prompt_groups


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


if __name__ == '__main__':
    unittest.main()
