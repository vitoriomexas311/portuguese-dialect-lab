import unittest
import numpy as np
from ptdialect.calibration_error_report import reliability,risk_curve,account_errors,matching_metrics,arrays
from ptdialect.metrics import detection_metrics,deployed_detection_metrics

class CalibrationErrorControls(unittest.TestCase):
    def setUp(self):
        self.y=np.array([0,0,1]);self.p=np.array([[.9,.1],[.4,.6],[.2,.8]]);self.groups=['a','a','b']
    def test_account_mass_and_fixed_bins_include_exact_edges_and_one(self):
        rows,ece=reliability(self.y,self.p,self.groups)
        self.assertAlmostEqual(sum(r['account_weight_mass'] for r in rows),2)
        self.assertAlmostEqual(sum(r['mass_fraction'] for r in rows),1)
        self.assertEqual(sum(r['clips'] for r in rows),3);self.assertAlmostEqual(ece,.275)
        edge,_=reliability(np.array([0]),np.array([[1.,0.]]),['a']);self.assertEqual(edge[-1]['clips'],1)
    def test_legacy_float_bin_boundary_is_preserved_not_silently_rewritten(self):
        y=np.array([1]);p=np.array([[.6,.4]]);groups=['a']
        original=detection_metrics(y,p,groups,['A','B'])['ece_10_bins']
        partition=reliability(y,p,groups)[1]
        self.assertEqual(original,0.);self.assertAlmostEqual(partition,.6)
    def test_risk_uses_full_account_weights_without_refitting_threshold(self):
        curve=risk_curve(self.y,self.p,self.groups,.85);point=next(r for r in curve if r['is_stored_threshold'])
        self.assertAlmostEqual(point['coverage'],.25);self.assertEqual(point['risk'],0)
        self.assertAlmostEqual(point['all_reference_deployed_accuracy'],.25)
        self.assertIsNone(next(r for r in curve if r['threshold']==1.01)['risk'])
    def test_account_error_average_matches_deployed_accuracy(self):
        rows,concentration=account_errors(self.y,self.p,self.groups,.85)
        deployed=deployed_detection_metrics(self.y,self.p,self.groups,['A','B'],.85)
        self.assertAlmostEqual(np.mean([r['deployed_error_rate'] for r in rows]),1-deployed['accuracy'])
        self.assertEqual(concentration['largest_quarter_account_count'],1)
        self.assertFalse(any('speaker_hash' in row for row in rows))
    def test_metric_check_handles_nested_lists_strings_null_and_rejects_change(self):
        matching_metrics({'a':[{'x':.25},None,'A']},{'a':[{'x':.25},None,'A']})
        with self.assertRaises(ValueError):matching_metrics({'x':.3},{'x':.25})
    def test_saved_decision_and_same_account_label_invariants(self):
        values=[dict(id_hash=str(i),speaker_hash=g,reference=['A','B'][int(y)],probabilities=p.tolist(),accepted=bool(p.max()>=.85),deployed_prediction='A' if p.max()>=.85 else None) for i,(g,y,p) in enumerate(zip(self.groups,self.y,self.p))]
        row=dict(predictions=values,labels=['A','B'],evaluation_clips=3,abstention_threshold={'threshold':.85},deployed_metrics={'threshold':.85})
        arrays(row);values[0]['accepted']=False
        with self.assertRaises(ValueError):arrays(row)
        values[0]['accepted']=True;values[1]['reference']='B'
        with self.assertRaises(ValueError):arrays(row)
