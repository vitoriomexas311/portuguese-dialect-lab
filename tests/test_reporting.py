"""Plots must not pool different active-learning detectors or populations."""
import unittest
from ptdialect.reporting import active_plot_cohort


def row(feature='whisper',method=None,seed=42,**changes):
    result=dict(status='completed',rounds=[{'synthetic':True}]*5,labels=['A','B'],benchmark_identity='bench',
        evaluation_digest='dev',pool_seconds=100.,feature=feature,detector_method=method,
        strategy='random',seed=seed,created_at='1')
    result.update(changes);return result


class ReportingControls(unittest.TestCase):
    def test_actual_ensemble_and_legacy_linear_curves_never_mix(self):
        legacy=row();ensemble=row('multi_encoder','D27')
        selected=active_plot_cohort([legacy,ensemble],dict(method_id='D27',labels=['A','B'],benchmark_identity='bench'))
        self.assertEqual(selected,[ensemble])

    def test_repeats_and_other_populations_do_not_become_independent_seeds(self):
        old=row();new=row(created_at='2');other=row(seed=17);foreign=row(benchmark_identity='elsewhere')
        selected=active_plot_cohort([old,new,other,foreign],dict(method_id='D11',labels=['A','B'],benchmark_identity='bench'))
        self.assertEqual(len(selected),2);self.assertIn(new,selected);self.assertNotIn(old,selected)
        self.assertEqual(active_plot_cohort([{'status':'completed'}]),[])
