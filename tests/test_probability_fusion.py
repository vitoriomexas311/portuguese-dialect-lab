"""Pairing and bootstrap controls use invented labels/probabilities, never saved campaign scores."""
import copy
import unittest
import numpy as np
from ptdialect.benchmark import DataError
from ptdialect.metrics import speaker_weights
from ptdialect.probability_fusion_analysis import align_pair,paired_intervals,resample_group_indices


def source(method):
    rows=[]
    for group,label,count in (('a1','A',2),('a2','A',1),('b1','B',1),('b2','B',1)):
        for clip in range(count):rows.append(dict(id_hash=f'{group}-{clip}',speaker_hash=group,reference=label,
             probabilities=[.7,.3] if label=='A' else [.2,.8]))
    return dict(status='completed',evaluation_split='dev',method_id=method,run_id='fixture-'+method,code_commit='fixture',
        feature='multi_encoder' if method=='D27' else 'qwen_encoder',labels=['A','B'],benchmark_identity='fixture',
        benchmark_track='primary',training_digest='fixture-train',evaluation_digest='fixture-dev',condition_seconds=10,
        labeled_fraction=.8,seed=42,estimator_parameters={},predictions=rows)


class ProbabilityFusionControls(unittest.TestCase):
    def test_id_alignment_prevents_serialization_order_from_mispairing(self):
        a,b=source('D27'),source('D37');b['predictions'].reverse()
        _,_,ids,groups,y,p27,p37=align_pair(a,b)
        self.assertEqual(ids,[r['id_hash'] for r in a['predictions']])
        np.testing.assert_array_equal(p27,p37)

    def test_cohort_group_reference_label_and_parameter_guards(self):
        a=source('D27')
        changes=(('evaluation_split','test'),('seed',73),('evaluation_digest','other'),('labels',['B','A']),
                 ('estimator_parameters',{'C':.001}),('benchmark_identity','other'))
        for key,value in changes:
            b=source('D37');b[key]=value
            with self.assertRaises(DataError):align_pair(a,b)
        b=source('D37');b['predictions'][0]['speaker_hash']='wrong'
        with self.assertRaises(DataError):align_pair(a,b)
        b=source('D37');b['predictions'][0]['reference']='B'
        with self.assertRaises(DataError):align_pair(a,b)
        b=source('D37');b['predictions'][0]['probabilities']=[.3,.3]
        with self.assertRaises(DataError):align_pair(a,b)
        b=source('D37');b.pop('benchmark_identity')
        with self.assertRaises(DataError):align_pair(a,b)
        a['manifest_digest']=b['manifest_digest']='exact-fixture-manifest'
        self.assertIn('legacy',align_pair(a,b)[1])

    def test_repeated_group_draws_keep_multiplicity_with_new_ids(self):
        class RepeatFirst:
            def choice(self,values,size,replace):return [values[0]]*size
        a=source('D27');_,_,_,speakers,y,_,_=align_pair(a,source('D37'))
        ix,new_groups=resample_group_indices(y,speakers,RepeatFirst())
        self.assertEqual(len(set(new_groups)),4)
        self.assertEqual(int(sum(speakers[ix]=='a1')),4)
        weights=speaker_weights(new_groups)
        self.assertEqual(float(weights[speakers[ix]=='a1'].sum()),2)

    def test_identical_outcomes_have_paired_zero_difference_intervals(self):
        _,_,_,speakers,y,p,_=align_pair(source('D27'),source('D37'))
        intervals=paired_intervals(y,{'D27':p,'D37':p,'fixed_four_encoder':p},speakers,n=20,seed=42)
        for interval in intervals.values():
            self.assertEqual((interval['low'],interval['high']),(0,0))
            self.assertTrue(interval['paired'])
            self.assertTrue(interval['repeated_group_copies_have_distinct_bootstrap_IDs'])


if __name__=='__main__':unittest.main()
