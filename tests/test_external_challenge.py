"""Literal controls only: no reserved audio, real detector load or encoder."""
import copy
import hashlib
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from ptdialect.external_challenge import (LABELS,binding,header_cohort,qualify_load_cost,forecast,
                                         validate_artifact,run,worker)
from ptdialect.model_variants import helper_sha256


class ExternalChallengeTests(unittest.TestCase):
    @staticmethod
    def fixture():
        recipe={'method_id':'D02','estimator_parameters':{'C':1.},'feature_model_overrides':{},'feature_revisions':{},'feature_override_helper_sha256':helper_sha256()}
        choice={'selected_recipe':recipe,'selected':{'budget':1.},'both_budget_test_freezes':['chosen.json']}
        selection={'finalists':['D02'],'test_recipe':{'labeled_fraction':1.},'benchmark_identity':'national',
                   'selected_estimator_parameters':{'D02':{'C':1.}},'selected_feature_model_overrides':{'D02':{}},'selected_feature_revisions':{'D02':{}},'selected_feature_override_helper_sha256':{'D02':helper_sha256()}}
        test={'status':'completed','evaluation_split':'test','seed':42,'condition_seconds':10,'labels':LABELS,'method_id':'D02','selection_freeze':selection,
              'labeled_fraction':1.,'benchmark_identity':'national','estimator_parameters':{'C':1.},'feature_model_overrides':{},'feature_identities':[],
              'feature_override_helper_sha256':helper_sha256(),'feature':'mfcc','model_artifact_sha256':'a'*64,'temperature':{'T':2.},'abstention_threshold':{'threshold':.8}}
        return choice,selection,test

    def test_only_chosen_seed42_ten_second_canonical_national_test_is_eligible(self):
        choice,selection,test=self.fixture();self.assertEqual(binding(choice,selection,test,'chosen.json','a'*64),choice['selected_recipe'])
        for key,bad in [('evaluation_split','dev'),('seed',17),('condition_seconds',3),('labels',['region-a','region-b']),('labeled_fraction',.8),('status','running'),('model_artifact_sha256',None)]:
            changed=copy.deepcopy(test);changed[key]=bad
            with self.subTest(key=key),self.assertRaises(ValueError):binding(choice,selection,changed,'chosen.json','a'*64)
        with self.assertRaises(ValueError):binding(choice,selection,test,'other.json','a'*64)
        with self.assertRaises(ValueError):binding(choice,selection,test,'chosen.json','b'*64)

    def test_missing_allocation_blocks_before_any_frozen_cohort_access(self):
        with patch('ptdialect.external_challenge.validate_freeze',side_effect=AssertionError('must not enter')):
            with self.assertRaisesRegex(ValueError,'allocation'):run('unused')
            with self.assertRaisesRegex(ValueError,'allocation'):worker('unused')

    def test_header_audit_never_filters_bad_or_overlapping_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);rows=[]
            for i,label in enumerate(LABELS):
                path=root/f'{i}.wav';path.write_bytes(f'literal-{i}'.encode())
                rows.append(dict(id=str(i),path=str(path),dataset='voxforge-pt',source='literal fixture',speaker_id=f'g{i}',recording_id=f's{i}',
                                 label=label,label_provenance='self_report:fixture',license='GPL-3.0-or-later',split='test',cohort_role='external_challenge_only',duration=5.,audio_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            header=lambda path:SimpleNamespace(duration=5.,frames=80000,samplerate=16000,channels=1)
            private,summary=header_cohort(rows,[],header,expected_counts=False)
            self.assertEqual(len(private),2);self.assertFalse(summary['waveform_decoded'])
            self.assertTrue(all('text' not in row for row in private))
            with self.assertRaisesRegex(ValueError,'Whole frozen'):header_cohort(rows,[],header)
            with self.assertRaisesRegex(ValueError,'speaker/session'):header_cohort(rows,[rows[0]],header,expected_counts=False)
            with self.assertRaisesRegex(ValueError,'header audit'):
                header_cohort(rows,[],lambda path:SimpleNamespace(duration=0.,frames=0,samplerate=16000,channels=1),expected_counts=False)
            changed=copy.deepcopy(rows);changed[1]['path']=changed[0]['path'];changed[1]['audio_sha256']=changed[0]['audio_sha256']
            with self.assertRaisesRegex(ValueError,'ambiguity|review'):header_cohort(changed,[],header,expected_counts=False)

    def test_forecast_uses_qualified_observed_costs_not_missing_zero(self):
        cost={'known':True,'estimated_rtf':.1,'provenance':[{'event_digest':'event'}]}
        blocked=qualify_load_cost(cost,{});self.assertFalse(forecast(blocked,1000,830)['passed'])
        qualified=qualify_load_cost(cost,{'features':{'x':{'event_digest':'event','observed_model_load_seconds_excluded':2.}}})
        measured=forecast(qualified,1000,830);self.assertAlmostEqual(measured['estimated_seconds'],305.5);self.assertTrue(measured['passed'])
        self.assertFalse(forecast(qualified,100000,830)['passed'])

    def test_existing_inference_calibration_and_stored_threshold_no_fit(self):
        from ptdialect.inference import _probabilities,_threshold
        class LiteralEstimator:
            classes_=np.array([1,0])
            def fit(self,*args):raise AssertionError('No challenge fitting permitted')
            def predict_proba(self,X):return np.array([[.9,.1]])
        artifact={'estimator':LiteralEstimator(),'labels':LABELS,'temperature':{'T':2.},'abstention_threshold':{'threshold':.8}}
        p,status=_probabilities(artifact,np.zeros((1,2)))
        np.testing.assert_allclose(p,[.25,.75])
        threshold,origin=_threshold(artifact,None)
        self.assertEqual(threshold,.8);self.assertEqual(origin,'stored_empirical_threshold');self.assertLess(p.max(),threshold)
        self.assertEqual(status['status'],'stored_temperature_applied')

    def test_artifact_calibration_training_and_source_metadata_must_match(self):
        artifact={'training_digest':'training','labels':LABELS,'feature':'mfcc','code_commit':'commit','temperature':{'T':2.},'abstention_threshold':{'threshold':.8},
                  'estimator_parameters':{'C':1.},'feature_model_overrides':{},'feature_override_helper_sha256':helper_sha256(),
                  'feature_identities':[],'feature_routing':None,'feature_revisions':{},'feature_width':140}
        expected={k:copy.deepcopy(v) for k,v in artifact.items()}
        pins,threshold=validate_artifact(artifact,expected);self.assertEqual(pins,{});self.assertEqual(threshold,.8)
        changed=copy.deepcopy(artifact);changed['training_digest']='other'
        with self.assertRaisesRegex(ValueError,'training_digest'):validate_artifact(changed,expected)
        changed=copy.deepcopy(artifact);changed['temperature']={'T':-1};bad_expected={**expected,'temperature':{'T':-1}}
        with self.assertRaisesRegex(ValueError,'temperature'):validate_artifact(changed,bad_expected)


if __name__=='__main__':unittest.main()
