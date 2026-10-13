"""Literal public ordinal fixtures only; no actual source/model/cache/quality reads."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import f1_score

from ptdialect import external_reporting as report
from ptdialect.io import write_json
from ptdialect.metrics import detection_metrics,deployed_detection_metrics,speaker_weights


class ExternalReportControls(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        previous=Path.cwd();os.chdir(self.tmp.name);self.addCleanup(os.chdir,previous)
        self.rows=[]
        for index in range(830):
            br=index<814;account=f'account-{index%90:03}' if br else f'account-{90+index%2:03}'
            self.rows.append(dict(row=index,account=account,reference='pt-BR' if br else 'pt-PT'))
        self.y=np.array([report.LABELS.index(row['reference']) for row in self.rows]);self.groups=np.array([row['account'] for row in self.rows])
        self.probabilities={}
        for method in report.METHODS:
            p=np.tile([.85,.15],(830,1))
            if method=='D38':
                for index,row in enumerate(self.rows):
                    if row['account']=='account-091':p[index]=[.15,.85]
            elif method=='D11':
                p[814:]=[.15,.85]
                for index in range(0,814,10):p[index]=[.2,.8]
            self.probabilities[method]=p
        self.thresholds={'D38':.9,'D34':.5,'D11':.8}
        self.calibration=dict(split='dev',ordered_id_digest='dev',speaker_set_digest='groups')
        population=dict(training_digest='same-primary-mask',evaluation_digest='same-canonical-heldout',calibration_identity=self.calibration,labels=report.LABELS)
        self.plan=dict(schema='external-primary-contrast-plan-v1',methods=list(report.METHODS),
            cohort=dict(by_label=report.COUNTS,labels=report.LABELS,identity='source830',ordered_id_digest='frozen-order'),
            component_identities={name:{'feature':name} for name in ('xlsr','wavlm','whisper','qwen_encoder')},
            candidates={method:dict(artifact={'sha256':str(i+1)*64},expected={'abstention_threshold':{'threshold':self.thresholds[method]},'calibration_identity':self.calibration},
                matched_population=population) for i,method in enumerate(report.METHODS)},private_cohort={'path':'RAW_SECRET_PRIVATE_INDEX'})
        write_json('primary-selection.json',dict(finalists=list(report.METHODS),test_recipe={'labeled_fraction':.8}))
        self.plan['primary_selection']=report.binding('primary-selection.json')
        write_json('main-selection.json',dict(finalists=['D38'],test_recipe={'labeled_fraction':1.}))
        self.freeze=dict(artifact_sha256='4'*64,challenge_identity='source830',ordered_challenge_id_digest='frozen-order',
            header_audit=dict(clips=830,accounts=92,by_label=report.COUNTS),artifact_expected={'abstention_threshold':{'threshold':.7},'labels':report.LABELS},
            test_selection='main-selection.json',test_selection_sha256=report.sha('main-selection.json'))
        write_json('freeze.json',self.freeze);self.plan['external_freeze']=report.binding('freeze.json')
        write_json('plan.json',self.plan)
        self.main=dict(schema='chosen-national-voxforge-result-v1',status='completed',freeze_sha256=report.sha('freeze.json'),artifact_sha256='4'*64,
            whole_cohort_clips=830,accounts=92,pt_PT_accounts=2,selection_changed=False,policy_retrained=False,threshold=.7,
            **self.metrics(self.probabilities['D38'],.7),
            anonymous_predictions=[dict(row,probabilities=p.tolist(),accepted=bool(p.max()>=.7)) for row,p in zip(self.rows,self.probabilities['D38'])])
        write_json('main.json',self.main)
        self.contrast=dict(schema='external-primary-contrast-result-v1',status='completed',quality_scored=True,
            plan=report.binding('plan.json'),whole_cohort_clips=830,accounts=92,pt_PT_accounts=2,labels=report.LABELS,
            selection_changed=False,policy_retrained=False,calibration_refitted=False,frontend_recomputed=False,source_audio_opened=False,forbidden_calls={},
            component_cache_audit=[dict(feature=name,rows=830,cache_hits=830,computed=0,identity=identity) for name,identity in self.plan['component_identities'].items()],
            training_digest=population['training_digest'],calibration_identity=self.calibration,
            main_deployment_context=dict(result=report.binding('main.json'),labeled_fraction=1.,metrics_not_pooled=True),
            methods={method:dict(artifact_sha256=self.plan['candidates'][method]['artifact']['sha256'],labeled_fraction=.8,seed=42,duration_seconds=10,
                threshold=self.thresholds[method],**self.metrics(self.probabilities[method],self.thresholds[method])) for method in report.METHODS},
            anonymous_predictions=[dict(row,methods={method:dict(probabilities=self.probabilities[method][i].tolist(),accepted=bool(self.probabilities[method][i].max()>=self.thresholds[method]))
                for method in report.METHODS}) for i,row in enumerate(self.rows)])
        write_json('contrast.json',self.contrast);Path('protocol.md').write_text('literal synthetic protocol')
        for name,value in (('read_committed_json',lambda path:json.loads(Path(path).read_text())),('revision',lambda:'synthetic-source')):
            mocked=patch.object(report,name,side_effect=value);mocked.start();self.addCleanup(mocked.stop)
        mocked=patch.object(report,'PROTOCOL','protocol.md');mocked.start();self.addCleanup(mocked.stop)

    def metrics(self,p,threshold):
        def interval(deployed):return dict(low=0.,high=1.,resamples=1000,unit='speaker',stratified_by_reference_label=True,
            metric='deployed_all_reference_macro_f1' if deployed else 'closed_set_macro_f1',fixed_threshold=threshold if deployed else None)
        return dict(closed_set_metrics=detection_metrics(self.y,p,self.groups,report.LABELS),
                    deployed_metrics=deployed_detection_metrics(self.y,p,self.groups,report.LABELS,threshold),
                    closed_set_interval=interval(False),deployed_interval=interval(True))

    def test_all_three_pairs_are_predeclared_with_separate_budget_one_context(self):
        value=report.prepare('main.json','contrast.json',resamples=10)
        self.assertEqual(value['schema'],'external-national-comparison-report-v1')
        self.assertEqual([(v['a'],v['b']) for v in value['paired'][::2]],list(report.PAIRS))
        self.assertEqual(len(value['paired']),6)
        self.assertEqual(value['matched_primary']['labeled_fraction'],.8)
        self.assertEqual(value['chosen_context']['labeled_fraction'],1.)
        self.assertFalse(value['chosen_context']['fair_matched_budget_method_comparison'])
        self.assertFalse(value['model_selection_changed'])

    def test_reject_all_has_zero_coverage_and_null_selective_accuracy(self):
        value=report.prepare('main.json','contrast.json',resamples=2)
        deployed=value['matched_primary']['models']['D38']['deployed']
        self.assertEqual(deployed['coverage'],0);self.assertEqual(deployed['accuracy'],0)
        self.assertIsNone(deployed['accepted_only_accuracy'])
        self.contrast['methods']['D38']['deployed_metrics']['accepted_only_accuracy']=1.
        write_json('contrast.json',self.contrast)
        with self.assertRaisesRegex(ValueError,'Reject-all'):report.prepare('main.json','contrast.json',resamples=2)

    def test_same_count_different_ordinal_or_account_membership_fails(self):
        original=copy.deepcopy(self.contrast)
        self.contrast['anonymous_predictions'][-1]['row']=0;write_json('contrast.json',self.contrast)
        with self.assertRaisesRegex(ValueError,'ordinal'):report.prepare('main.json','contrast.json',resamples=2)
        self.contrast=original;self.contrast['anonymous_predictions'][-1]['account']='account-000';write_json('contrast.json',self.contrast)
        with self.assertRaisesRegex(ValueError,'constant-reference|support'):report.prepare('main.json','contrast.json',resamples=2)

    def test_missing_ordinals_skip_pairing_instead_of_using_marginal_ci(self):
        self.contrast.pop('anonymous_predictions');write_json('contrast.json',self.contrast)
        value=report.prepare('main.json','contrast.json',resamples=2)
        self.assertEqual(value['paired'],[]);self.assertTrue(value['paired_status'].startswith('skipped'))

    def test_accepted_account_support_must_match_public_predictions(self):
        self.contrast['methods']['D34']['deployed_metrics']['accepted_speakers']=1
        write_json('contrast.json',self.contrast)
        with self.assertRaisesRegex(ValueError,'support'):report.prepare('main.json','contrast.json',resamples=2)

    def test_incomplete_method_wrong_budget_or_cache_compute_never_publishes(self):
        original=copy.deepcopy(self.contrast)
        for change in ('method','budget','cache'):
            self.contrast=copy.deepcopy(original)
            if change=='method':self.contrast['methods'].pop('D11')
            elif change=='budget':self.contrast['methods']['D34']['labeled_fraction']=1.
            else:self.contrast['component_cache_audit'][0]['computed']=1
            write_json('contrast.json',self.contrast)
            with self.subTest(change=change),self.assertRaises(ValueError):report.prepare('main.json','contrast.json',resamples=2)

    def test_duplicate_cluster_copies_keep_independent_weights(self):
        strata={0:['a','b'],1:['c','d']};indices={'a':np.array([0,1]),'b':np.array([2]),'c':np.array([3,4,5]),'d':np.array([6])}
        class RepeatFirst:
            def choice(self,values,size,replace):return [values[0]]*size
        ix,w=report._bootstrap_draw(strata,indices,RepeatFirst())
        expected=speaker_weights(['copy0']*2+['copy1']*2+['copy2']*3+['copy3']*3)
        np.testing.assert_allclose(w,expected);self.assertAlmostEqual(w.sum(),4.)
        np.testing.assert_array_equal(ix,[0,1,0,1,3,4,5,3,4,5])
        y=np.array([0,0,1,1,1,1,0]);prediction=np.array([0,-1,0,1,0,-1,0])
        expected_f1=f1_score(y[ix],prediction[ix],labels=[0,1],average='macro',sample_weight=w,zero_division=0)
        self.assertAlmostEqual(report._macro_f1(y[ix],prediction[ix],w),expected_f1)

    def test_identical_predictions_yield_zero_paired_intervals(self):
        p=np.array([[.9,.1],[.8,.2],[.2,.8],[.1,.9]])
        result=report.paired_differences(np.array([0,0,1,1]),np.array(['a','b','c','d']),
            {method:p for method in report.METHODS},{method:.85 for method in report.METHODS},resamples=10)
        for value in result:self.assertEqual((value['a_minus_b'],value['low'],value['high']),(0.,0.,0.))

    def test_figures_and_source_tables_export_aggregates_only(self):
        value=report.prepare('main.json','contrast.json',resamples=2)
        report.render(value,'rendered')
        self.assertTrue((Path('rendered')/'matched-primary.png').exists())
        self.assertTrue((Path('rendered')/'matched-deployment-confusion.svg').exists())
        text='\n'.join(path.read_text() for path in Path('rendered').iterdir() if path.suffix in {'.json','.csv','.md','.svg'})
        for forbidden in ('RAW_SECRET_PRIVATE_INDEX','anonymous_predictions','probabilities','account-000'):self.assertNotIn(forbidden,text)
        with self.assertRaises(FileExistsError):report.render(value,'rendered')


if __name__=='__main__':unittest.main()
