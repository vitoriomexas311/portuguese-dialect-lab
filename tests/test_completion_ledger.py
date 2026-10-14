import json
from pathlib import Path
import unittest
from unittest.mock import patch
from ptdialect.completion_ledger import metadata,aggregate,generate,copied_evidence_path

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

    def test_copy_precedence_preserves_payload_but_cannot_add_english_execution(self):
        value=dict(schema='actual-conditional-english-test-v1',status='completed',split='test',code_commit='source',quality_evaluated=True,
                   results={'selected':{'translation_metrics':{'n':100}}})
        original=row('results/conditional-english/real.json',value)
        copied=row('results/pipelines/p/evidence/sources/001.json',value)
        self.assertEqual(copied['category'],'copied_public_metadata')
        self.assertEqual(copied['record_role'],'metadata_copy')
        self.assertEqual(copied['recognized_profile'],original['recognized_profile'])
        self.assertEqual(copied['status'],'completed');self.assertEqual(copied['code_commit'],'source')
        self.assertFalse(copied['scientific_execution_eligible']);self.assertIsNone(copied['scored_recipe_count_claim'])
        self.assertIsNone(copied['reported_result_recipe_count'])
        self.assertIn('not_a_new_quality',copied['quality_state'])
        out=aggregate([original,copied])
        self.assertEqual(sum(r['scientific_execution_eligible'] for r in (original,copied)),1)
        self.assertEqual(len(out['byte_identical_records']),1)

    def test_unknown_copied_schema_stays_explicitly_unclassified_at_payload_level(self):
        item=row('results/bundle/evidence/sources/u.json',dict(schema='future-v99',status='failed'))
        self.assertEqual(item['category'],'copied_public_metadata');self.assertEqual(item['status'],'failed')
        self.assertEqual(item['declared_schema'],'future-v99');self.assertIsNone(item['recognized_profile'])
        self.assertEqual(item['payload_schema_classification'],'unclassified');self.assertTrue(item['unclassified_reason'])
        self.assertFalse(item['scientific_execution_eligible'])

    def test_copy_detection_requires_exact_result_directory_components(self):
        self.assertTrue(copied_evidence_path('results/evidence/sources/a.json'))
        self.assertTrue(copied_evidence_path('results/pipelines/p/evidence/sources/a.json'))
        for path in ('results/asr/evidence-sources/a.json','results/evidence/source/a.json','outside/evidence/sources/a.json'):
            self.assertFalse(copied_evidence_path(path))

    def test_derived_dev_wrappers_are_not_executions_even_when_completed(self):
        for schema in ('verified-derived-asr-dev-evidence-v1','verified-derived-english-dev-evidence-v1'):
            item=row('results/pipelines/p/derived.json',dict(schema=schema,status='completed',split='dev',quality_evaluated=True))
            self.assertEqual(item['record_role'],'derivation');self.assertEqual(item['status'],'completed')
            self.assertFalse(item['scientific_execution_eligible']);self.assertIn('not_a_new_quality',item['quality_state'])

    def test_composite_policy_is_configuration_and_missing_status_stays_missing(self):
        item=row('results/pipelines/p/policy.json',dict(kind='verified-national-composite-pipeline-v1',frozen=True))
        self.assertEqual(item['category'],'composite_pipeline_policies');self.assertEqual(item['record_role'],'freeze_or_configuration')
        self.assertEqual(item['status'],'not_reported');self.assertFalse(item['scientific_execution_eligible'])

    def test_copy_takes_precedence_over_derivation_without_losing_recognized_schema(self):
        item=row('results/pipelines/q/evidence/sources/derived.json',dict(schema='verified-derived-asr-dev-evidence-v1',status='completed'))
        self.assertEqual(item['record_role'],'metadata_copy');self.assertEqual(item['payload_schema_classification'],'recognized')
        self.assertEqual(item['recognized_profile'],'verified-derived-asr-dev-evidence-v1')

    def test_actual_repair_schema_profiles_preserve_nonquality_roles_and_statuses(self):
        expected={
            'current-core-verification-v1':('core_tests_and_reproduction','implementation_control','passed'),
            'offline-opus-cache-preflight-v1':('runtime_preflights','preflight','passed'),
            'english-offline-loader-transition-v1':('prospective_runtime_transitions','prospective_transition','passed'),
            'mlx-mt-tokenizer-container-diagnosis-v1':('runtime_diagnostics','diagnostic','reproduced'),
            'mlx-mt-tokenizer-flat-list-preflight-v1':('runtime_preflights','preflight','passed'),
            'mlx-mt-functional-generation-smoke-v1':('synthetic_functional_smokes','functional_smoke','completed'),
            'english-mlx-tokenizer-transition-v1':('prospective_runtime_transitions','prospective_transition','passed')}
        for schema,(category,role,status) in expected.items():
            with self.subTest(schema=schema):
                item=row('results/infrastructure/fixture.json',dict(schema=schema,status=status))
                self.assertEqual(item['recognized_profile'],schema);self.assertEqual(item['category'],category)
                self.assertEqual(item['record_role'],role);self.assertEqual(item['status'],status)
                self.assertEqual(item['quality_state'],'not_a_quality_measurement')
                self.assertFalse(item['scientific_execution_eligible'])

    def test_synthetic_generation_two_strings_is_one_unscored_smoke_not_two_methods(self):
        item=row('results/infrastructure/smoke.json',dict(schema='mlx-mt-functional-generation-smoke-v1',status='completed',
                 requested_strings=2,completed_strings=2,quality_evaluated=False,corpus_or_references_opened=False,
                 private_output='/private',runtime={'worker':{'outputs':['private synthetic output']}}))
        self.assertEqual(item['dimensions']['completed_strings'],2)
        self.assertEqual(item['dimensions']['requested_strings'],2)
        self.assertFalse(item['dimensions']['quality_evaluated'])
        out=aggregate([item]);self.assertEqual(out['groups'][0]['record_count'],1)
        self.assertEqual(out['detector_configuration_statuses'],{})
        self.assertNotIn('/private',json.dumps(item));self.assertNotIn('private synthetic output',json.dumps(item))

    def test_prospective_transition_cannot_promote_embedded_metric_flags_to_quality(self):
        item=row('results/conditional-english/transition.json',dict(schema='english-mlx-tokenizer-transition-v1',status='completed',
                 quality_evaluated=True,split='test',results={'x':{'translation_metrics':{'n':100}}}))
        self.assertEqual(item['quality_state'],'not_a_quality_measurement')
        self.assertFalse(item['scientific_execution_eligible']);self.assertIsNone(item['scored_recipe_count_claim'])

    def test_future_diagnostic_schema_stays_unclassified_even_with_familiar_fields(self):
        item=row('results/infrastructure/preflight.json',dict(schema='mlx-mt-tokenizer-flat-list-preflight-v99',status='passed',
                 model_loaded=False,quality_evaluated=False))
        self.assertEqual(item['category'],'unclassified');self.assertIsNone(item['recognized_profile'])
        self.assertEqual(item['status'],'passed');self.assertFalse(item['scientific_execution_eligible'])

    def test_copy_precedence_also_applies_to_new_actual_preflight_schemas(self):
        item=row('results/pipelines/x/evidence/sources/preflight.json',dict(schema='offline-opus-cache-preflight-v1',status='passed'))
        self.assertEqual(item['record_role'],'metadata_copy');self.assertEqual(item['recognized_profile'],'offline-opus-cache-preflight-v1')
        self.assertFalse(item['scientific_execution_eligible'])

    def test_actual_unlabeled_functional_execution_preserves_counts_without_quality(self):
        item=row('results/functional-pipeline/fixture.json',dict(schema='functional-national-pipeline-verification-v1',
                 status='verified_functional_only',seconds=65,actual_native_asr_calls=3,actual_native_metal_verified=True,
                 empty_portuguese_chunks=0,empty_english_chunks=0,quality_evaluated=False,reference_accuracy_available=False,
                 word_timestamps_validated=False,model_policy_reselected=False,bindings={'/private':'digest'},
                 predictions=[{'portuguese':'PRIVATE_TEXT','english':'PRIVATE_TRANSLATION'}]))
        self.assertEqual(item['category'],'functional_pipeline_verification')
        self.assertEqual(item['record_role'],'functional_execution_verification')
        self.assertEqual(item['status'],'verified_functional_only')
        self.assertEqual(item['dimensions']['actual_native_asr_calls'],3);self.assertEqual(item['dimensions']['seconds'],65)
        self.assertTrue(item['dimensions']['actual_native_metal_verified'])
        self.assertFalse(item['dimensions']['reference_accuracy_available'])
        self.assertEqual(item['quality_state'],'not_a_quality_measurement');self.assertFalse(item['scientific_execution_eligible'])
        out=aggregate([item]);self.assertEqual(out['groups'][0]['record_count'],1);self.assertEqual(out['detector_configuration_statuses'],{})
        for private in ('/private','PRIVATE_TEXT','PRIVATE_TRANSLATION'):self.assertNotIn(private,json.dumps(item))

    def test_failed_functional_verification_does_not_become_completed_or_quality(self):
        item=row('results/functional-pipeline/failed.json',dict(schema='functional-national-pipeline-verification-v1',
                 status='failed_functional_verification',quality_evaluated=False,error='private runtime detail'))
        self.assertEqual(item['status'],'failed_functional_verification')
        self.assertEqual(item['quality_state'],'not_a_quality_measurement');self.assertFalse(item['scientific_execution_eligible'])
        self.assertNotIn('actual_native_asr_calls',item['dimensions'])
        self.assertNotIn('private runtime detail',json.dumps(item))

    @staticmethod
    def cached_contrast():
        return dict(schema='external-primary-contrast-result-v1',status='completed',quality_scored=True,
            whole_cohort_clips=830,accounts=92,pt_PT_accounts=2,
            methods={m:{'closed_set_metrics':{'fixture':1},'deployed_metrics':{'fixture':1}} for m in ('D38','D34','D11')},
            policy_retrained=False,calibration_refitted=False,source_audio_opened=False,frontend_recomputed=False,selection_changed=False,
            watchdog={'status':'completed','process_exit_code':0,'cleanup':{'complete':True},'surviving_owned_pids':[]})

    def test_cached_external_three_recipes_are_one_measured_comparison_not_new_methods(self):
        item=row('results/external-primary-comparison/c/result.json',self.cached_contrast())
        self.assertEqual(item['category'],'cached_external_comparison')
        self.assertEqual(item['execution_mode'],'cached_frozen_heads_only')
        self.assertEqual(item['record_role'],'cached_comparison_execution')
        self.assertEqual(item['quality_state'],'measured_cached_comparison_claim')
        self.assertEqual(item['reported_result_recipe_count'],3);self.assertEqual(item['scored_recipe_count_claim'],3)
        out=aggregate([item]);self.assertEqual(out['groups'][0]['record_count'],1);self.assertEqual(out['detector_configuration_statuses'],{})
        self.assertFalse(item['dimensions']['frontend_recomputed'])

    def test_cached_external_plan_is_metadata_and_main_full_budget_remains_separate(self):
        plan=row('results/external-primary-comparison/plan.json',dict(schema='external-primary-contrast-plan-v1',new_method_count=0))
        main=row('results/external-voxforge/result.json',dict(schema='chosen-national-voxforge-result-v1',status='completed',
            closed_set_metrics={'fixture':1},deployed_metrics={'fixture':1}))
        contrast=row('results/external-primary-comparison/c/result.json',self.cached_contrast())
        self.assertEqual(plan['record_role'],'plan');self.assertEqual(plan['status'],'not_reported')
        self.assertEqual(plan['quality_state'],'not_a_quality_measurement')
        self.assertEqual(len(aggregate([main,contrast])['groups']),2)
        self.assertNotEqual(main['category'],contrast['category'])

    def test_cached_external_partial_failed_or_changed_execution_never_claims_complete_quality(self):
        for field,value in [('status','failed_guarded_attempt'),('quality_scored',False),('methods',{}),
              ('source_audio_opened',True),('calibration_refitted',True),('whole_cohort_clips',829),
              ('mode','smoke'),('quality_evaluated',False),
              ('watchdog',{'status':'completed','process_exit_code':2,'cleanup':{'complete':True},'surviving_owned_pids':[]}),
              ('watchdog',{'status':'completed','process_exit_code':0,'cleanup':None,'surviving_owned_pids':[]})]:
            with self.subTest(field=field):
                payload=self.cached_contrast();payload[field]=value
                item=row('results/external-primary-comparison/c/result.json',payload)
                self.assertNotEqual(item['quality_state'],'measured_cached_comparison_claim')
                self.assertIsNone(item['scored_recipe_count_claim'])

    def test_copied_cached_external_result_cannot_duplicate_scored_recipes(self):
        item=row('results/pipelines/c/evidence/sources/contrast.json',self.cached_contrast())
        self.assertEqual(item['record_role'],'metadata_copy');self.assertFalse(item['scientific_execution_eligible'])
        self.assertIsNone(item['reported_result_recipe_count']);self.assertIsNone(item['scored_recipe_count_claim'])
