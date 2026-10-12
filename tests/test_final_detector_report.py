"""Literal final-evidence fixtures; no real test outputs or generator call."""
import copy
import unittest
from ptdialect.final_detector_report import build_report
from ptdialect.io import digest


class FinalDetectorReportTests(unittest.TestCase):
    @staticmethod
    def freeze(methods=('D01','D02'),budget=.8,note='one',durations=(3,10,30),bench='bench'):
        value={'finalists':list(methods),'validation_winner':methods[0],'benchmark_identity':bench,'benchmark_track':'exploratory','notes':[note],
               'test_recipe':{'seeds':[17,42,73],'duration_seconds':list(durations),'labeled_fraction':budget,'maximum_per_label_train':10000,'maximum_per_label_test':10000,'bootstrap_speaker_resamples':1000},
               'selected_estimator_parameters':{mid:{} for mid in methods},'selected_feature_model_overrides':{mid:{} for mid in methods},'selected_feature_revisions':{mid:{} for mid in methods}}
        return {'path':f'selection-{note}.json','sha256':digest(value),'selection':value}

    @staticmethod
    def row(freeze,method='D01',seed=42,duration=10,score=.6,deployed=True):
        selection=freeze['selection'];labels=['a','b'];matrix=[[.5,.5],[.5,.5]]
        closed={'speaker_balanced_macro_f1':score,'accuracy':score,'speakers':2,'confusion_matrix':matrix}
        deploy={'speaker_balanced_macro_f1':score-.1,'accuracy':score-.1,'coverage':.8,'accepted_only_accuracy':.75,
                'confusion_matrix_with_abstention':[[.4,.4,.2],[.4,.4,.2]],'confusion_prediction_labels':[*labels,'__abstain__']}
        ci={'low':.2,'high':.9,'resamples':1000,'unit':'speaker','stratified_by_reference_label':True}
        row={'run_id':f'{method}-test-s{seed}-{duration}-{freeze["sha256"][:8]}','started_at':'literal','status':'completed','evaluation_split':'test',
             'selection_freeze':selection,'method_id':method,'seed':seed,'condition_seconds':duration,'benchmark_identity':selection['benchmark_identity'],
             'labeled_fraction':selection['test_recipe']['labeled_fraction'],'estimator_parameters':{},'feature_model_overrides':{},'feature_identities':[],
             'training_digest':f'training-{seed}-{selection["test_recipe"]["labeled_fraction"]}','evaluation_digest':'same-test-IDs','labels':labels,
             'training_clips':10,'training_speakers':4,'evaluation_clips':2,'unlabeled_pool_clips':2,'closed_set_metrics':closed,'metrics':closed,
             'deployed_metrics':deploy if deployed else None,'confidence_interval':ci,'deployed_confidence_interval':ci if deployed else None,
             'confidence_status':'fixture-stored-temperature','model_artifact_sha256':digest({'method':method,'seed':seed,'duration':duration}),
             'predictions':[{'id_hash':'id-a','speaker_hash':'g-a','reference':'a'},{'id_hash':'id-b','speaker_hash':'g-b','reference':'b'}]}
        return {'path':row['run_id']+'.json','record':row}

    def test_frozen_winner_retained_and_seeds_summarized_without_ranking(self):
        f=self.freeze(durations=(10,));runs=[self.row(f,method,seed,score=.5 if method=='D01' else .9) for method in ('D01','D02') for seed in (17,42,73)]
        report=build_report([f],runs);self.assertEqual(len(report['groups']),2)
        for group in report['groups']:self.assertEqual(group['validation_winner'],'D01')
        self.assertTrue(report['groups'][0]['is_frozen_validation_winner'])
        self.assertFalse(report['groups'][1]['is_frozen_validation_winner'])
        self.assertEqual(report['groups'][0]['three_seed_stability']['scores']['closed_f1'],{'mean':.5,'min':.5,'max':.5})
        self.assertNotIn('standard_error',str(report))

    def test_missing_failed_and_recorded_unavailable_are_not_zero(self):
        f=self.freeze(methods=('D01',));done=self.row(f);failed=self.row(f,seed=17);failed['record']['status']='timed_out'
        checkpoint={'state':{'selection_sha256':f['sha256'],'unavailable_conditions':[{'requested_seconds':30,'maximum_test_clip_seconds':11.,'reason':'no natural30s clip'}]}}
        report=build_report([f],[done,failed],[checkpoint]);by={g['template']['duration']:g for g in report['groups']}
        self.assertEqual(by[3]['seeds']['42']['status'],'missing')
        self.assertEqual(by[10]['seeds']['17']['status'],'timed_out')
        self.assertIsNone(by[10]['seeds']['17']['scores']['closed_f1'])
        self.assertEqual(by[30]['seeds']['42']['status'],'unavailable')
        self.assertIsNone(by[30]['seeds']['42']['scores']['closed_f1'])
        self.assertEqual(by[10]['three_seed_stability']['status'],'incomplete')
        self.assertIsNone(by[10]['three_seed_stability']['scores']['closed_f1']['mean'])

    def test_budget_and_augmented_populations_remain_distinct(self):
        a=self.freeze(methods=('D01',),durations=(10,),note='a');b=self.freeze(methods=('D01',),durations=(10,),budget=1.,note='b');c=self.freeze(methods=('D01',),durations=(10,),budget=1.,note='c',bench='augmented')
        r=build_report([a,b,c],[self.row(a),self.row(b),self.row(c)])
        self.assertEqual(len(r['groups']),3)
        self.assertEqual(len({g['group_id'] for g in r['groups']}),3)
        self.assertEqual(len(r['shared_test_populations']),1)

    def test_inconsistent_ids_or_membership_block_report(self):
        f=self.freeze(methods=('D01',),durations=(10,));a=self.row(f,seed=17);b=self.row(f,seed=42)
        b['record']['evaluation_digest']='different-test-IDs'
        with self.assertRaisesRegex(ValueError,'Inconsistent test IDs'):build_report([f],[a,b])
        b=self.row(f);b['record']['predictions'][1]['id_hash']='id-a'
        with self.assertRaisesRegex(ValueError,'duplicate'):build_report([f],[b])
        b=self.row(f);b['record']['predictions'][1]['id_hash']='changed-member'
        with self.assertRaisesRegex(ValueError,'membership'):build_report([f],[a,b])

    def test_deployed_null_remains_unmeasured(self):
        f=self.freeze(methods=('D01',),durations=(10,));r=build_report([f],[self.row(f,seed=seed,deployed=False) for seed in (17,42,73)])
        group=r['groups'][0];self.assertIsNone(group['seeds']['42']['deployed_confusion_matrix'])
        self.assertIsNone(group['seeds']['42']['scores']['coverage'])
        self.assertIsNone(group['three_seed_stability']['scores']['deployed_f1']['mean'])
        self.assertEqual(group['seeds']['42']['deployed_interval']['status'],'unmeasured')

    def test_duplicate_actual_recipe_under_distinct_freezes_is_disclosed(self):
        a=self.freeze(methods=('D01',),durations=(10,),note='a');b=self.freeze(methods=('D01',),durations=(10,),note='b')
        r=build_report([a,b],[self.row(a),self.row(b)])
        self.assertEqual(len(r['groups']),2)
        self.assertEqual(len(r['duplicate_actual_recipes_across_freezes']),1)
        self.assertFalse(r['duplicate_actual_recipes_across_freezes'][0]['independent_replication'])
        self.assertEqual(len(r['exact_artifacts_reused_across_groups']),1)

    def test_conflicting_completed_attempts_never_select_higher_test_score(self):
        f=self.freeze(methods=('D01',),durations=(10,));a=self.row(f,score=.5);b=self.row(f,score=.9)
        with self.assertRaisesRegex(ValueError,'Conflicting completed'):build_report([f],[a,b])
        identical=copy.deepcopy(a);identical['path']='duplicate.json'
        report=build_report([f],[a,identical])
        self.assertEqual(report['groups'][0]['seeds']['42']['duplicate_completed_attempt_count'],2)
        self.assertEqual(report['groups'][0]['seeds']['42']['scores']['closed_f1'],.5)

    def test_render_explicit_natural_unavailability_and_honest_threshold_legend(self):
        import tempfile
        from pathlib import Path
        from ptdialect.final_detector_report import render
        freeze=self.freeze(methods=('D01',),durations=(30,))
        checkpoint={'state':{'selection_sha256':freeze['sha256'],'unavailable_conditions':[{'requested_seconds':30,'maximum_test_clip_seconds':11.,'reason':'no natural30s clip'}]}}
        report=build_report([freeze],[],[checkpoint])
        with tempfile.TemporaryDirectory() as directory:
            render(report,directory)
            score=next(Path(directory).rglob('seed42-30s.svg')).read_text()
            confusion=next(Path(directory).rglob('frozen-winner-confusion-30s.svg')).read_text()
            self.assertIn('Unavailable: insufficient natural 30s audio',score)
            self.assertIn('abstentions count as errors',score.lower())
            self.assertNotIn('rejects wrong',score)
            self.assertIn('Confusion unavailable; no evaluated audio',confusion)


if __name__=='__main__':unittest.main()
