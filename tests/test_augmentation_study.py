"""No-model matched-population and final data-choice freeze controls."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ptdialect.augmentation_study import matched_views,choose_with_data_tie,freeze
from ptdialect.io import write_json
from ptdialect.full_label_study import sha


class AugmentationStudyTests(unittest.TestCase):
    @staticmethod
    def rows():
        return [dict(id=f'{split}-{label}',speaker_id=f'{split}-{label}',recording_id=f'{split}-{label}',
                     label=label,split=split,duration=5.) for split in ('train','dev','test') for label in ('a','b')]

    def test_both_data_views_use_all_labels_and_exact_dev_order(self):
        original=self.rows();extra=dict(id='extra',speaker_id='extra',recording_id='extra',label='a',split='train',duration=4.)
        views=matched_views(original,original+[extra],['a','b'])
        self.assertEqual(views['original']['labeled']['clips'],2)
        self.assertEqual(views['augmented']['labeled']['clips'],3)
        self.assertEqual(views['original']['pool']['clips'],0)
        self.assertEqual(views['original']['dev'],views['augmented']['dev'])

    def test_changed_prefix_or_new_dev_row_blocks(self):
        original=self.rows();changed=copy.deepcopy(original);changed[0]['duration']=6.
        with self.assertRaisesRegex(ValueError,'prefix'):matched_views(original,changed,['a','b'])
        with self.assertRaisesRegex(ValueError,'TRAIN'):
            matched_views(original,original+[dict(id='new',speaker_id='new',recording_id='new',label='a',split='dev',duration=4.)],['a','b'])

    def test_exact_data_tie_prefers_original_but_real_score_gain_is_retained(self):
        base=dict(score=.8,estimated_inference_rtf=.1,shortlist_order=0,budget=1.,data_choice='original')
        aug={**base,'data_choice':'augmented'}
        self.assertIs(choose_with_data_tie([aug,base]),base)
        improved={**aug,'score':.801};self.assertIs(choose_with_data_tie([base,improved]),improved)
        partial={**base,'budget':.8};self.assertIs(choose_with_data_tie([base,partial]),partial)

    def test_augmented_winner_uses_new_identity_full_labels_and_exact_d38_routing(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);base_dir=root/'base';base_dir.mkdir();directory=root/'aug';directory.mkdir()
            base_plan_path=base_dir/'plan.json';write_json(base_plan_path,{'fixture':True});plan_path=directory/'plan.json';write_json(plan_path,{'fixture':True})
            original_selection=root/'original.json';write_json(original_selection,{'fixture':'primary unchanged'})
            budget_paths=[base_dir/f'budget-{b}.json' for b in (.8,1.)]
            for path in budget_paths:write_json(path,{'fixture':'budget unchanged'})
            base_choice=base_dir/'deployment-choice.json';write_json(base_choice,{'plan_sha256':sha(base_plan_path),'both_budget_test_freezes':[str(p) for p in budget_paths]})
            original_bytes={str(p):p.read_bytes() for p in [original_selection,*budget_paths,base_choice]}
            aug_manifest=root/'aug.jsonl';aug_manifest.write_text('');old_manifest=root/'old.jsonl';old_manifest.write_text('')
            base={'labels':['a','b'],'benchmark_identity':'oldbench','variants':{str(b):{'labeled':{'ordered_id_digest':f'old{b}'},'dev':{'ordered_id_digest':'dev'}} for b in (.8,1.)}}
            routing={'schema':'literal-test-routing','component_order':['xlsr','wavlm','whisper','qwen']}
            recipes=[];base_rows={};jobs=[]
            for index,mid in enumerate(('D01','D02','D38')):
                recipe={'recipe_id':mid,'method_id':mid,'estimator_parameters':{},'feature_model_overrides':{},'feature_revisions':{},
                        'feature_override_helper_sha256':None,'feature_routing':routing if mid=='D38' else None,'source_classifier_rtf':.01,'shortlist_order':index}
                recipes.append(recipe)
                for budget in (.8,1.):
                    row={'status':'completed','evaluation_split':'dev','method_id':mid,'seed':42,'condition_seconds':10,'labeled_fraction':budget,
                         'training_digest':f'old{budget}','evaluation_digest':'dev','labels':['a','b'],'estimator_parameters':{},'feature_model_overrides':{},
                         'feature_identities':[],'benchmark_identity':'oldbench','feature_routing':recipe['feature_routing'],'feature':'fixture','metrics':{'speaker_balanced_macro_f1':.6}}
                    path=base_dir/f'{mid}-{budget}.json';write_json(path,row);base_rows[mid,budget]=(row,str(path))
                aug=copy.deepcopy(row);aug.update(training_digest='new1.0',benchmark_identity='newbench',metrics={'speaker_balanced_macro_f1':.9 if mid=='D38' else .6})
                path=directory/f'{mid}-aug.json';write_json(path,aug);jobs.append({'recipe_id':mid,'status':'completed','evidence':str(path)})
            write_json(directory/'development-runs.json',{'plan_sha256':sha(plan_path),'jobs':jobs})
            value={'base_plan_file':str(base_plan_path),'base_plan_sha256':sha(base_plan_path),'selection_file':str(original_selection),
                   'selection_sha256':sha(original_selection),'recipes':recipes,'labels':['a','b'],'benchmark_track':'exploratory',
                   'augmented_manifest':str(aug_manifest),'original_manifest':str(old_manifest),'augmented_benchmark_identity':'newbench',
                   'views':{'augmented':{'labeled':{'ordered_id_digest':'new1.0'},'dev':{'ordered_id_digest':'dev'}}}}
            costs=root/'costs.json';write_json(costs,{})
            with patch('ptdialect.augmentation_study.validate_plan',return_value=(value,base)),patch('ptdialect.augmentation_study.base_run',side_effect=lambda path,recipe,budget:base_rows[recipe['recipe_id'],budget]),patch('ptdialect.augmentation_study.read_committed_json',side_effect=lambda path:json.loads(Path(path).read_text())),patch('ptdialect.costs.feature_cost',return_value={'known':False,'estimated_rtf':None}):
                result=freeze(plan_path,cost_file=costs,commit=False)
            selected=json.loads(Path(result['test_selection']).read_text())
            self.assertEqual(len(result['candidates']),9)
            self.assertEqual(result['selected']['data_choice'],'augmented')
            self.assertEqual(selected['benchmark_identity'],'newbench')
            self.assertEqual(selected['test_recipe']['labeled_fraction'],1.)
            self.assertEqual(selected['selected_feature_routing'],{'D38':routing})
            self.assertEqual(selected['test_recipe']['duration_seconds'],[3,10])
            self.assertFalse(result['test_execution_in_this_helper'])
            for path,data in original_bytes.items():self.assertEqual(Path(path).read_bytes(),data)


if __name__=='__main__':unittest.main()
