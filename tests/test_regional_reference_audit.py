import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from ptdialect.regional_reference_audit import dev_only,edit,agreement,dsp,source_join,validate_predictions,audit,aggregate,MODELS

class RegionalReferenceAuditControls(unittest.TestCase):
    def test_authorization_gate_precedes_private_plan_or_audio_access(self):
        with patch('ptdialect.regional_reference_audit.read_committed_json') as read:
            with self.assertRaisesRegex(ValueError,'authorization'):audit('none')
            read.assert_not_called()
    def test_nondev_lines_skipped_before_json_decode(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'fixture.jsonl';path.write_text('{"split":"test", THIS LINE MUST NEVER PARSE\n'+json.dumps({'id':'d','split':'dev','text':'fixture'})+'\n')
            rows=dev_only(path);self.assertEqual([r['id'] for r in rows],['d'])
    def test_exact_frozen_normalizer_and_real_empty_hypothesis_are_retained(self):
        self.assertEqual(edit('Olá, mundo!','olá mundo')['wer'],0)
        self.assertEqual(edit('Olá mundo','')['wer'],1)
    def test_machine_agreement_only_flags_unadjudicated_ambiguity(self):
        value=agreement('one reference',dict.fromkeys(['a','b','c','d','e'],'other words'))
        self.assertTrue(value['high_agreement_reference_disagreement']);self.assertIn('not independent truth',value['interpretation'])
    def test_numerical_audio_proxies_not_linguistic_judgments(self):
        quiet=dsp(np.zeros(320),16000);self.assertEqual(quiet['rms'],0);self.assertEqual(quiet['quiet_20ms_frame_fraction'],1)
        full=dsp(np.ones((320,1)),16000);self.assertEqual(full['near_fullscale_sample_fraction'],1);self.assertEqual(full['quiet_20ms_frame_fraction'],0)
        with self.assertRaises(ValueError):dsp(np.array([np.nan]),16000)
    def test_source_join_only_matching_dev_keys_and_votes(self):
        row=dict(id='commonvoice17:clip',speaker_id='commonvoice17:account',text='source',sentence_id='s',original_accent='interior',original_variant='br')
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'validated.tsv';path.write_text('client_id\tpath\tsentence\tsentence_id\taccents\tvariant\tup_votes\tdown_votes\naccount\tclip.mp3\tsource\ts\tinterior\tbr\t2\t1\nnever\ttest.mp3\tUNTOUCHED\tx\tx\tx\t0\t0\n')
            result=source_join([row],path)[row['id']]
        self.assertTrue(result['reference_exact']);self.assertTrue(result['account_exact']);self.assertEqual(result['down_votes'],1)
    def test_prediction_reference_or_cohort_mismatch_blocks(self):
        rows=[dict(id='d',speaker_id='s',label='L',text='source')]
        values=[dict(id='d',speaker_id='s',label='L',reference_pt='source',prediction='',task='transcribe',prompt=None)]
        self.assertEqual(validate_predictions(rows,values),{'d':''})
        values[0]['reference_pt']='changed'
        with self.assertRaises(ValueError):validate_predictions(rows,values)

    def test_account_macro_does_not_weight_twenty_clip_account_twenty_times(self):
        rows=[]
        for i in range(21):
            error=1 if i==0 else 0
            rows.append(dict(label='L',account='one' if i==0 else 'twenty',reference_words=1,duration=4,reference_words_per_second=.25,source=None,
                format_flags=dict.fromkeys(['replacement_character','nonwhitespace_control','html_like_markup','line_break','has_digit','reference_rate_over_six_words_per_second'],False),
                dsp=dict(rms=.1,peak=.2,near_fullscale_sample_fraction=0,near_zero_sample_fraction=0,quiet_20ms_frame_fraction=0,sample_rate=16000),
                agreement=dict(mean_pairwise_word_discrepancy=0,maximum_exact_normalized_agreement=5,high_agreement_reference_disagreement=False),
                models={m:dict(errors=error,words=1,wer=error) for m in MODELS}))
        out=aggregate(rows)['L']
        self.assertEqual(out['speaker_macro_WER']['medium'],.5)
        self.assertNotAlmostEqual(out['speaker_macro_WER']['medium'],1/21)
