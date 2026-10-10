"""DEV-only evidence and matched-population arithmetic; no real data files."""
import copy
import unittest
from ptdialect.development_growth_report import validate_point,matched_delta


class DevelopmentGrowthReportTests(unittest.TestCase):
    def test_dev_point_requires_exact_frozen_support_and_recipe(self):
        recipe={'method_id':'D01','estimator_parameters':{},'feature_model_overrides':{},'feature_revisions':{}}
        context={'labeled':{'ordered_id_digest':'train','clips':10,'groups':3},'dev':{'ordered_id_digest':'dev','clips':4,'groups':2}}
        row={'status':'completed','evaluation_split':'dev','seed':42,'condition_seconds':10,'method_id':'D01','labeled_fraction':.8,
             'benchmark_identity':'bench','training_digest':'train','evaluation_digest':'dev','training_clips':10,'training_speakers':3,'evaluation_clips':4,
             'metrics':{'speakers':2},'estimator_parameters':{},'feature_model_overrides':{},'feature_identities':[]}
        self.assertTrue(validate_point(row,recipe,'task',context,.8,'bench'))
        for field,bad in [('evaluation_split','test'),('training_digest','wrong'),('evaluation_digest','another'),('training_clips',11),('labeled_fraction',1.)]:
            changed=copy.deepcopy(row);changed[field]=bad
            with self.subTest(field=field),self.assertRaises(ValueError):validate_point(changed,recipe,'task',context,.8,'bench')

    def test_only_matched_full_dev_points_form_a_difference(self):
        lower=dict(task='fine5',recipe_id='D27',method_id='D27',evaluation_digest='same',checkpoint_overrides={},estimator_parameters={},revision_pins={},feature_identities=[],feature_routing=None,
                   data_choice='original',budget=.8,evidence='old.json',evidence_sha256='old-sha',macro_f1=.5,per_class_recall={'a':.4,'b':.6})
        upper={**lower,'budget':1.,'evidence':'new.json','evidence_sha256':'new-sha','macro_f1':.55,'per_class_recall':{'a':.6,'b':.5}}
        result=matched_delta(lower,upper);self.assertAlmostEqual(result['macro_f1_difference'],.05)
        self.assertAlmostEqual(result['per_class_recall_difference']['a'],.2)
        self.assertNotIn('p_value',result);self.assertNotIn('confidence_interval',result)
        for field,bad in [('evaluation_digest','unmatched'),('checkpoint_overrides',{'whisper':'another'}),('estimator_parameters',{'C':2.})]:
            with self.subTest(field=field),self.assertRaises(ValueError):matched_delta(lower,{**upper,field:bad})

    def test_training_data_comparison_can_change_benchmark_not_dev(self):
        a=dict(task='fine5',recipe_id='D27',method_id='D27',evaluation_digest='same',checkpoint_overrides={},estimator_parameters={},revision_pins={},feature_identities=[],feature_routing=None,
               data_choice='original',budget=1.,evidence='original.json',evidence_sha256='one',macro_f1=.5,per_class_recall={'a':.5})
        b={**a,'data_choice':'augmented','evidence':'augmented.json','macro_f1':.45}
        result=matched_delta(a,b);self.assertAlmostEqual(result['macro_f1_difference'],-.05)
        self.assertEqual(result['from']['data_choice'],'original');self.assertEqual(result['to']['data_choice'],'augmented')


if __name__=='__main__':unittest.main()
