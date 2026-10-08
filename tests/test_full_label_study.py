"""No-model controls for immutable recipes, matched dev and separate freezes."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ptdialect.full_label_study import (populations,support,difference,recipe_from_source,
                                        choose_candidate,execution_scope,validate_result,plan,freeze,sha,ensure_no_test_runs)
from ptdialect.io import write_json


class FullLabelTests(unittest.TestCase):
    def test_full_dev_same_both_budgets_and_all_groups_at_one(self):
        rows=[]
        for label in ('a','b'):
            for group in range(5):
                for clip in range(4):rows.append(dict(id=f't-{label}-{group}-{clip}',speaker_id=f't-{label}-{group}',label=label,split='train',duration=12.))
            for clip in range(60):rows.append(dict(id=f'd-{label}-{clip}',speaker_id=f'd-{label}-{clip//10}',label=label,split='dev',duration=5.))
        partial,pool,dev=populations(rows,['a','b'],.8);full,empty,dev2=populations(rows,['a','b'],1.)
        self.assertEqual([r['id'] for r in dev],[r['id'] for r in dev2])
        self.assertEqual(len(dev),120);self.assertEqual(len(full),40);self.assertEqual(empty,[])
        self.assertFalse({r['speaker_id'] for r in partial}&{r['speaker_id'] for r in pool})
        self.assertEqual(len(partial)+len(pool),len(full))
        screen,_,olddev=populations(rows,['a','b'],.8,10,50)
        self.assertEqual(difference(dev,olddev)['added_clips'],20)
        costs=support(full);self.assertEqual(costs['groups'],10)
        self.assertEqual(costs['original_audio_seconds'],480.)
        self.assertEqual(costs['condition_audio_seconds'],400.)

    @staticmethod
    def source_fixture():
        selection={'benchmark_identity':'bench','selected_estimator_parameters':{'D11':{'C':.1}},
                   'selected_feature_model_overrides':{'D11':{'whisper':'openai/whisper-medium'}},
                   'selected_feature_revisions':{'D11':{'openai/whisper-medium':'a'*40}},
                   'selected_feature_override_helper_sha256':{'D11':'b'*64}}
        source={'run_id':'source','method_id':'D11','status':'completed','evaluation_split':'dev','seed':42,'condition_seconds':10,'labeled_fraction':.8,
                'benchmark_identity':'bench','estimator_parameters':{'C':.1},'feature_model_overrides':{'whisper':'openai/whisper-medium'},
                'feature_identities':[{'model_id':'openai/whisper-medium','revision':'a'*40}],
                'feature_override_helper_sha256':'b'*64,'feature':'whisper','predict_seconds':.1,'evaluation_audio_seconds':100.}
        return selection,source

    def test_original_recipe_parameters_checkpoint_and_pins_cannot_drift(self):
        selection,source=self.source_fixture();recipe=recipe_from_source(selection,'D11','source',source,0)
        self.assertEqual(recipe['estimator_parameters'],{'C':.1})
        for field,bad in [('estimator_parameters',{'C':1.}),('feature_model_overrides',{}),('labeled_fraction',1.),('evaluation_split','test')]:
            changed=copy.deepcopy(source);changed[field]=bad
            with self.subTest(field=field),self.assertRaises(ValueError):recipe_from_source(selection,'D11','source',changed,0)
        source.pop('predict_seconds')
        self.assertIsNone(recipe_from_source(selection,'D11','source',source,0)['source_classifier_rtf'])

    def test_legacy_source_is_bound_by_exact_full_manifest_not_an_unrecorded_identity(self):
        selection,source=self.source_fixture();source.pop('benchmark_identity')
        with self.assertRaises(ValueError):recipe_from_source(selection,'D11','source',source,0)
        selection['manifest_digest']='d'*64;source['manifest_digest']='d'*64
        result=recipe_from_source(selection,'D11','source',source,0)
        self.assertEqual(result['source_identity_binding'],'exact_original_manifest_digest_legacy_missing_portable_identity')
        source['manifest_digest']='e'*64
        with self.assertRaises(ValueError):recipe_from_source(selection,'D11','source',source,0)

    def test_original_near_tie_cost_rule_unknown_and_budget_exact_ties(self):
        def c(score,cost,order=0,budget=.8):return dict(score=score,estimated_inference_rtf=cost,shortlist_order=order,budget=budget)
        high=c(.9,None);cheap=c(.897,.1,1)
        self.assertIs(choose_candidate([high,cheap]),cheap)
        self.assertIs(choose_candidate([high,c(.894,.01,1)]),high)
        self.assertIs(choose_candidate([high,c(.899,None,1)]),high)
        partial=c(.9,.1,0,.8);full=c(.901,.1,0,1.)
        self.assertIs(choose_candidate([partial,full]),full)
        exact=c(.9,.1,0,1.);self.assertIs(choose_candidate([exact,partial]),partial)

    def test_four_encoder_source_requires_exact_frozen_routing(self):
        selection,source=self.source_fixture()
        for field in ('selected_estimator_parameters','selected_feature_model_overrides','selected_feature_revisions','selected_feature_override_helper_sha256'):
            selection[field]['D38']=selection[field].pop('D11')
        selection['selected_feature_model_overrides']['D38']={}
        source.update(method_id='D38',feature_model_overrides={},feature_routing={'source':'pinned'})
        selection['selected_feature_routing']={'D38':{'source':'pinned'}}
        recipe=recipe_from_source(selection,'D38','source',source,0)
        self.assertEqual(recipe['feature_routing'],source['feature_routing'])
        source['feature_routing']={'source':'changed'}
        with self.assertRaisesRegex(ValueError,'differs'):recipe_from_source(selection,'D38','source',source,0)

    def test_cache_only_and_allocation_guards_restore_pins(self):
        from ptdialect import features,mlx_features
        before=dict(features.MODEL_REVISIONS)
        recipe={'feature_revisions':{'fake/model':'a'*40},'feature_override_helper_sha256':None}
        with self.assertRaisesRegex(ValueError,'allocation'):
            with execution_scope(recipe,True,False,''):pass
        with execution_scope(recipe,False,False,''):
            self.assertEqual(features.MODEL_REVISIONS,recipe['feature_revisions'])
            for call in (lambda:features._FrozenEncoder(None,None,None),lambda:features._audio({}),lambda:mlx_features._execute(None,None)):
                with self.assertRaisesRegex(RuntimeError,'cache-only'):call()
        self.assertEqual(features.MODEL_REVISIONS,before)

    @staticmethod
    def result_fixture(budget=.8,method='D01'):
        value={'labels':['a','b'],'benchmark_identity':'bench','variants':{str(budget):{'labeled':{'ordered_id_digest':f'train{budget}'},'dev':{'ordered_id_digest':'dev'}}}}
        recipe={'method_id':method,'estimator_parameters':{},'feature_model_overrides':{},'feature_revisions':{}}
        row={'status':'completed','evaluation_split':'dev','method_id':method,'seed':42,'condition_seconds':10,'labeled_fraction':budget,
             'training_digest':f'train{budget}','evaluation_digest':'dev','labels':['a','b'],'estimator_parameters':{},'feature_model_overrides':{},'feature_identities':[],'benchmark_identity':'bench'}
        return value,recipe,row

    def test_test_split_or_unmatched_training_budget_cannot_be_used(self):
        value,recipe,row=self.result_fixture();self.assertTrue(validate_result(value,recipe,.8,row))
        for field,bad in [('evaluation_split','test'),('training_digest','wrong'),('labeled_fraction',1.),('seed',17),('feature_identities',[{'model_id':'new/model','revision':'a'*40}])]:
            changed=copy.deepcopy(row);changed[field]=bad
            with self.subTest(field=field),self.assertRaises(ValueError):validate_result(value,recipe,.8,changed)
        with patch('ptdialect.full_label_study.read_committed_json',side_effect=AssertionError('no premature selection read')):
            with self.assertRaisesRegex(ValueError,'screening'):plan('unused','unused')

    def test_prior_detection_test_blocks_adaptive_selection_even_if_failed(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'test.json';write_json(path,{'method_id':'D11','evaluation_split':'test','status':'failed'})
            with self.assertRaisesRegex(ValueError,'precede'):ensure_no_test_runs(folder)
            write_json(path,{'method_id':'D11','evaluation_split':'dev','status':'completed'})
            ensure_no_test_runs(folder)

    def test_separate_budget_freezes_preserve_primary_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);plan_path=root/'plan.json';write_json(plan_path,{'fixture':True})
            original_path=root/'original.json';original={'benchmark_identity':'bench','benchmark_track':'primary','manifest_digest':'manifest','finalists':['D38','D02','D03']};write_json(original_path,original);original_bytes=original_path.read_bytes()
            value={'selection_file':str(original_path),'selection_sha256':sha(original_path),'labels':['a','b'],'benchmark_identity':'bench','recipes':[],
                   'variants':{str(b):{'labeled':{'ordered_id_digest':f'train{b}'},'dev':{'ordered_id_digest':'dev'}} for b in (.8,1.)}}
            jobs=[]
            for index,method in enumerate(original['finalists']):
                _,recipe,_=self.result_fixture(method=method);recipe.update(recipe_id=method,source_classifier_rtf=.01,shortlist_order=index,feature_override_helper_sha256=None)
                if method=='D38':recipe['feature_routing']={'source':'pinned'}
                value['recipes'].append(recipe)
                for budget in (.8,1.):
                    _,_,row=self.result_fixture(budget,method);row.update(feature='mfcc',predict_seconds=.1,metrics={'speaker_balanced_macro_f1':.8 if method=='D38' and budget==1. else .6})
                    if method=='D38':row['feature_routing']=recipe['feature_routing']
                    path=root/f'{method}-{budget}.json';write_json(path,row);jobs.append(dict(recipe_id=method,budget=budget,status='completed',evidence=str(path)))
            write_json(root/'development-runs.json',{'plan_sha256':sha(plan_path),'jobs':jobs});cost=root/'costs.json';write_json(cost,{})
            with patch('ptdialect.full_label_study.validate_plan',return_value=value),patch('ptdialect.full_label_study.read_committed_json',side_effect=lambda p:json.loads(Path(p).read_text())),patch('ptdialect.costs.feature_cost',return_value={'known':False,'estimated_rtf':None}):
                result=freeze(plan_path,cost_file=cost,commit=False)
            self.assertEqual(original_path.read_bytes(),original_bytes)
            self.assertEqual(result['selected']['budget'],1.)
            freezes=[json.loads(Path(p).read_text()) for p in result['both_budget_test_freezes']]
            self.assertEqual([f['test_recipe']['labeled_fraction'] for f in freezes],[.8,1.])
            self.assertTrue(all(f['finalists']==['D38'] and f['selected_feature_routing']['D38']=={'source':'pinned'} and f['test_recipe']['seeds']==[17,42,73] and f['test_recipe']['duration_seconds']==[3,10] for f in freezes))
            self.assertFalse(result['test_execution_in_this_helper'])


if __name__=='__main__':unittest.main()
