import json
from pathlib import Path
import unittest
from unittest.mock import patch
from ptdialect.completion_ledger import metadata,aggregate,generate

PROFILES=json.loads((Path(__file__).parents[1]/'configs/completion-ledger-profiles.v1.json').read_text())['profiles']

def row(path,value):return metadata(path,json.dumps(value).encode(),PROFILES)

class CompletionLedgerControls(unittest.TestCase):
    def test_final_gate_precedes_all_git_and_output_access(self):
        with patch('ptdialect.completion_ledger.subprocess.check_output') as git:
            with self.assertRaisesRegex(ValueError,'coordinator'):generate()
            git.assert_not_called()
    def test_namespace_and_exact_content_signature_not_completed_filename(self):
        unknown=row('results/asr/completed.json',{'status':'completed'})
        self.assertEqual(unknown['category'],'unclassified')
        unknown=row('results/asr/a.json',dict(schema='future-asr-v9',status='completed',run_id='r',backend='native',model='m',task='transcribe',condition='generic',split='dev'))
        self.assertEqual(unknown['category'],'unclassified')
    def test_smoke_and_wrapper_success_not_quality(self):
        native=row('results/native-campaign/c/a.json',dict(campaign_id='c',stage='probe',attempt=1,process={},campaign_config_sha256='s',status='completed'))
        self.assertEqual(native['quality_state'],'not_a_quality_measurement')
        smoke=row('results/asr/a.json',dict(run_id='r',backend='mlx',model='m',task='transcribe',condition='generic',split='train',status='smoke_passed',mode='smoke',asr_metrics={'status':'unmeasured'}))
        self.assertEqual(smoke['quality_state'],'no_complete_quality_claim')
    def test_english_one_record_three_recipe_counts_not_three_independent_runs(self):
        value=dict(schema='actual-conditional-english-test-v1',status='completed',split='test',quality_evaluated=True,
                   results={str(i):{'translation_metrics':{'n':100}} for i in range(3)})
        item=row('results/english/test.json',value);out=aggregate([item])
        self.assertEqual(out['groups'][0]['record_count'],1);self.assertEqual(item['scored_recipe_count_claim'],3)
        value['status']='failed';value['quality_evaluated']=False
        failed=row('results/english/failed.json',value);self.assertIsNone(failed['scored_recipe_count_claim'])
    def test_preparation_has_no_functional_inference_claim_and_nested_history_separate(self):
        qc=row('results/data/qc.json',dict(schema='functional-fixture-preparation-qc-v1',model_loaded=False,quality_evaluated=False,actual_inference_chunks='not_run',all_finite=True))
        self.assertEqual(qc['category'],'functional_preparation');self.assertEqual(qc['status'],'not_reported')
        history=row('results/infrastructure/staging.json',dict(schema='functional-staging-attempt-history-v1',attempts=[{'status':'syntax_error'},{'status':'sequential_staging_completed'}]))
        g=aggregate([history])['groups'][0];self.assertEqual(g['record_count'],1);self.assertEqual(sum(g['embedded_history_status_counts'].values()),2)
    def test_duplicates_and_shared_cohort_disclosed_without_pooled_total(self):
        base=dict(run_id='r',method_id='D27',evaluation_split='test',status='completed',benchmark_identity='b',evaluation_digest='e',training_digest='t',seed=42,condition_seconds=10,labeled_fraction=.8,metrics={'speaker_balanced_macro_f1':.5})
        a=row('results/experiments/D27/a.json',base);b=row('results/experiments/D27/b.json',dict(base,run_id='second'))
        out=aggregate([a,b]);self.assertEqual(len(out['reused_detector_recipe_records']),1);self.assertEqual(len(out['shared_cohort_records']),1)
        self.assertNotIn('grand_total',out)
    def test_core_failure_and_nested_setup_preserved_without_private_strings(self):
        record=row('results/infrastructure/core.json',dict(status='passed',test_count=300,test_log_sha256='log',source_commit='source',earlier_setup_attempt={'status':'failed_setup_not_code_regression','reason':'private'},private_output='/private',predictions=[{'speaker_id':'private'}]))
        self.assertEqual(record['category'],'core_tests_and_reproduction');self.assertEqual(record['dimensions']['test_count'],300)
        self.assertEqual(record['embedded_history_units'][0]['role'],'environment_setup_not_code_test_regression')
        self.assertNotIn('/private',json.dumps(record));self.assertNotIn('speaker_id',json.dumps(record))
    def test_unknown_malformed_json_not_silently_dropped_or_failed(self):
        item=metadata('results/new/a.json',b'{broken',PROFILES)
        self.assertEqual(item['category'],'unclassified');self.assertEqual(item['status'],'not_reported');self.assertEqual(len(item['sha256']),64)

    def test_asr_condition_split_model_status_strata_remain_separate(self):
        base=dict(run_id='r',backend='native',model='small',task='transcribe',condition='generic',split='dev',status='completed',asr_metrics={'status':'measured'})
        a=row('results/asr/a.json',base);b=row('results/asr/b.json',dict(base,model='medium',condition='predicted',status='failed'))
        group=aggregate([a,b])['groups'][0]
        self.assertEqual(len(group['dimension_status_counts']),2)
        self.assertEqual({g['dimensions']['condition'] for g in group['dimension_status_counts']},{'generic','predicted'})
