import unittest
from ptdialect.user_report import validate_inventory,validate_coverage,outcome_slots,relative_path,generate

class UserReportTests(unittest.TestCase):
    def test_exact_configuration_units_and_status_totals(self):
        v={'completed_method_ids':[f'D{i:02d}' for i in range(1,39)],'primary_configurations_completed':30,'supplemental_configurations_completed':8,'experiment_status_counts':{'completed':38,'failed':2},'experiment_records':40,'active_learning_status_counts':{'completed':72},'active_learning_records':72}
        self.assertTrue(validate_inventory(v));v['experiment_records']=41
        with self.assertRaises(ValueError):validate_inventory(v)
    def test_no_primary_leaf_from_unknown_support(self):
        v={'inventory':[{'target_id':str(i),'status':'unsupported','primary_supported':False} for i in range(30)],'status_counts':{'supported':0,'exploratory':0,'unsupported':30}}
        self.assertTrue(validate_coverage(v));v['inventory'][0]['primary_supported']=True
        with self.assertRaises(ValueError):validate_coverage(v)
    def test_pending_default_never_infers_completion(self):
        self.assertTrue(all(r['status']=='pending' for r in outcome_slots().values()))
    def test_outcome_requires_curated_pinned_aggregate(self):
        base={'schema':'approved-final-report-sections-v1','approval_context':'literal control','sections':{'asr':{'status':'completed','summary':'fixture'}}}
        with self.assertRaises(ValueError):outcome_slots(base)
        base['sections']['asr'].update(markdown_path='results/asr/README.md',markdown_sha256='a'*64,evidence_json='results/experiments/D11/test.json',evidence_sha256='b'*64,evidence_schema='fixture')
        with self.assertRaises(ValueError):outcome_slots(base)
        base['sections']['asr']['evidence_json']='results/asr/source-tables.json'
        self.assertEqual(outcome_slots(base)['asr']['status'],'completed')
    def test_repository_scoped_report_inputs(self):
        for p in ['/private/audio.json','../secrets.json','.artifacts/model.json']:
            with self.assertRaises(ValueError):relative_path(p)

    def test_final_inputs_rejected_before_any_source_read_without_opt_in(self):
        with self.assertRaisesRegex(ValueError,'require --include-final-outcomes'):
            generate(config='missing-config.json',outcomes='missing-outcome.json')
