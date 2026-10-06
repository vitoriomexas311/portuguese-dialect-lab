"""Refit equivalence requires actual probability agreement, not just equal F1."""
import json
from pathlib import Path
import tempfile
import unittest
from ptdialect.benchmark import DataError
from ptdialect.cohort_reporting import cohort_spec
from ptdialect.verify_four_encoder import verify


def fixture():
    run=dict(method_id='D38',run_id='fixture',feature='multi_encoder_qwen',status='completed',evaluation_split='dev',
        labels=['A','B'],training_digest='train',evaluation_digest='dev',condition_seconds=10,labeled_fraction=.8,seed=42,
        benchmark_track='primary',metrics={'speaker_balanced_macro_f1':1.},
        predictions=[dict(id_hash='a',speaker_hash='a',reference='A',probabilities=[.8,.2]),
                     dict(id_hash='b',speaker_hash='b',reference='B',probabilities=[.2,.8])])
    diagnostic=dict(status='completed_diagnostic',diagnostic_id='fixed_four_encoder_equal_vote',cohort=cohort_spec(run),
        predictions=run['predictions'][::-1],closed_set_metrics={'fixed_four_encoder':{'speaker_balanced_macro_f1':1.}})
    return run,diagnostic


class RefitVerificationControls(unittest.TestCase):
    def test_permuted_serialization_verifies_but_equal_score_different_probabilities_fails(self):
        run,diagnostic=fixture()
        with tempfile.TemporaryDirectory() as directory:
            a=Path(directory)/'run.json';b=Path(directory)/'diagnostic.json'
            a.write_text(json.dumps(run));b.write_text(json.dumps(diagnostic))
            self.assertEqual(verify(a,b)['status'],'refit_verified')
            run['predictions'][0]['probabilities']=[.801,.199];a.write_text(json.dumps(run))
            result=verify(a,b)
            self.assertEqual(result['status'],'refit_mismatch')
            self.assertEqual(result['argmax_mismatches'],0)
            self.assertGreater(result['maximum_absolute_probability_difference'],1e-5)

    def test_changed_reference_or_test_units_rejected(self):
        run,diagnostic=fixture()
        with tempfile.TemporaryDirectory() as directory:
            a=Path(directory)/'run.json';b=Path(directory)/'diagnostic.json'
            diagnostic['predictions'][0]=dict(diagnostic['predictions'][0],speaker_hash='wrong')
            a.write_text(json.dumps(run));b.write_text(json.dumps(diagnostic))
            with self.assertRaises(DataError):verify(a,b)
            run['evaluation_split']='test';a.write_text(json.dumps(run))
            with self.assertRaises(DataError):verify(a,b)


if __name__=='__main__':unittest.main()
