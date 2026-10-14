# Campaign completion ledger: separate evidence units

Source snapshot `0f376e66107793179248e8e9da92c46da4e86dc5`; committed public records only. This is a status/provenance ledger, not quality ranking or independent-method count.

No undifferentiated grand total is provided. Read each producer/namespace row separately: detector recipes/seeds/budgets, acquisition simulations, wrapper attempts, actual ASR studies, English evaluations/comparators, freezes, fixture preparation and implementation tests have different units. A status completed/passed may be unscored infrastructure. Missing status remains not_reported; unknown schema remains unclassified.

| Namespace | Category / producer profile | Records | Exact reported statuses | Quality semantics |
|---|---|---:|---|---|
| . | report_or_source_QA / curated-user-report-QA-v1 | 1 | `{"not_reported": 1}` | `{"not_a_quality_measurement": 1}` |
| . | unclassified / unclassified-legacy | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| . | unclassified / user-research-report-inventory-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| active | active_learning_simulations / legacy-active-simulation | 72 | `{"completed": 72}` | `{"completed_retrospective_simulation": 72}` |
| active | unclassified / unclassified-legacy | 4 | `{"not_reported": 4}` | `{"unclassified": 4}` |
| aggregation | unclassified / unclassified-legacy | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| asr | actual_asr_studies / legacy-asr-study | 17 | `{"completed": 16, "smoke_passed": 1}` | `{"measured_metric_claim": 16, "no_complete_quality_claim": 1}` |
| asr-conditioning | asr_conditioning_policy / portuguese-asr-dev-policy-freeze-v1 | 2 | `{"not_reported": 2}` | `{"not_a_quality_measurement": 2}` |
| asr-conditioning | asr_conditioning_prompt_jobs / controlled-asr-prompt-job-v1 | 6 | `{"completed": 6}` | `{"not_a_quality_measurement": 6}` |
| asr-conditioning | asr_conditioning_routing_replay / controlled-asr-routing-v1 | 2 | `{"completed": 2}` | `{"measured_replay_claim": 2}` |
| asr-conditioning | conditioning_binding_or_decisions / asr-detector-binding-v1 | 2 | `{"not_reported": 2}` | `{"not_a_quality_measurement": 2}` |
| asr-conditioning | conditioning_binding_or_decisions / audio-only-detector-map-v1 | 2 | `{"not_reported": 2}` | `{"not_a_quality_measurement": 2}` |
| asr-conditioning | execution_plans / asr-conditioning-plan-v1 | 4 | `{"not_reported": 4}` | `{"not_a_quality_measurement": 4}` |
| asr-conditioning | execution_plans / selected-asr-test-plan-v1 | 2 | `{"not_reported": 2}` | `{"not_a_quality_measurement": 2}` |
| asr-conditioning | heldout_selected_asr / actual-selected-asr-test-v1 | 2 | `{"completed": 2}` | `{"measured_metric_claim": 2}` |
| asr-conditioning | unclassified / conditioning-calibration-binding-preflight-v1 | 1 | `{"failed_preflight": 1}` | `{"unclassified": 1}` |
| asr-conditioning | unclassified / conditioning-producer-scope-plan-transition-v1 | 2 | `{"exact_prospective_source_parity_passed": 2}` | `{"unclassified": 2}` |
| asr-development | unclassified / aggregate-downstream-report-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| asr-final | unclassified / aggregate-downstream-report-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| asr-hypothesis-diagnostics | unclassified / unclassified-legacy | 1 | `{"completed": 1}` | `{"unclassified": 1}` |
| asr-queue | native_queue_envelopes / legacy-native-queue-envelope | 8 | `{"completed": 8}` | `{"not_a_quality_measurement": 8}` |
| augmentation | unclassified / augmentation-compatible-test-freeze-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| augmentation | unclassified / matched-train-augmentation-plan-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| augmentation | unclassified / matched-train-augmentation-runs-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| augmentation | unclassified / nine-variant-deployment-choice-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| augmentation | unclassified / unclassified-legacy | 4 | `{"completed": 4}` | `{"unclassified": 4}` |
| calibration-errors | report_or_source_QA / posthoc-calibration-errors-QA-v1 | 1 | `{"not_reported": 1}` | `{"not_a_quality_measurement": 1}` |
| calibration-errors | unclassified / posthoc-calibration-error-report-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| checkpoints | unclassified / unclassified-legacy | 15 | `{"completed": 2, "not_reported": 13}` | `{"unclassified": 15}` |
| cohorts | unclassified / unclassified-legacy | 5 | `{"not_reported": 5}` | `{"unclassified": 5}` |
| conditional-english | conditional_english_dev / actual-conditional-english-dev-v1 | 6 | `{"completed": 4, "failed": 2}` | `{"measured_metric_claim": 4, "no_complete_quality_claim": 2}` |
| conditional-english | conditional_english_test100 / actual-conditional-english-test-v1 | 1 | `{"completed": 1}` | `{"measured_metric_claim": 1}` |
| conditional-english | english_selection_freezes / conditional-english-selection-v1 | 1 | `{"not_reported": 1}` | `{"not_a_quality_measurement": 1}` |
| conditional-english | execution_plans / conditional-english-comparison-plan-v1 | 3 | `{"not_reported": 3}` | `{"not_a_quality_measurement": 3}` |
| conditional-english | prospective_runtime_transitions / english-mlx-tokenizer-transition-v1 | 1 | `{"passed": 1}` | `{"not_a_quality_measurement": 1}` |
| conditional-english | prospective_runtime_transitions / english-offline-loader-transition-v1 | 1 | `{"passed": 1}` | `{"not_a_quality_measurement": 1}` |
| controls | unclassified / unclassified-legacy | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| controls-regional | unclassified / unclassified-legacy | 2 | `{"not_reported": 2}` | `{"unclassified": 2}` |
| coverage | unclassified / unclassified-legacy | 2 | `{"not_reported": 2}` | `{"unclassified": 2}` |
| data | functional_preparation / functional-continuous-audio-fixture-v1 | 2 | `{"not_reported": 2}` | `{"not_a_quality_measurement": 2}` |
| data | functional_preparation / functional-fixture-preparation-qc-v1 | 1 | `{"not_reported": 1}` | `{"not_a_quality_measurement": 1}` |
| data | unclassified / cv22-fine-training-growth-audit-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| data | unclassified / cv22-fine-trainonly-append-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| data | unclassified / posthoc-regional-DEV-reference-audit-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| data | unclassified / regional-DEV-reference-audit-QA-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| data | unclassified / regional-reference-aggregate-figure-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| data | unclassified / translation-study-custodian-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| data | unclassified / unclassified-legacy | 24 | `{"audio_access_verified_primary_alignment_and_grouping_not_ready": 1, "blocked_primary_grouping_and_source_confound": 1, "completed_machine_alignment_unvalidated": 1, "exploratory_only": 1, "frozen_before_quality_inspection": 1, "metadata_audited_no_audio_acquisition": 1, "mixed_resolution_hierarchical_exploratory": 1, "not_reported": 15, "prepared": 1, "ready": 1}` | `{"unclassified": 24}` |
| development-growth | report_or_source_QA / development-growth-report-QA-v1 | 1 | `{"not_reported": 1}` | `{"not_a_quality_measurement": 1}` |
| development-growth | unclassified / dev-label-budget-data-growth-report-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| distance-novelty | unclassified / distance-novelty-output-qa-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| distance-novelty | unclassified / regional-train-distance-novelty-v1 | 1 | `{"completed": 1}` | `{"unclassified": 1}` |
| english-final | unclassified / aggregate-downstream-report-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| experiments | detector_experiments / legacy-detector-run | 193 | `{"blocked_data": 4, "completed": 185, "failed": 1, "invalid_provenance": 1, "smoke_passed": 1, "timed_out": 1}` | `{"measured_metric_claim": 185, "no_complete_quality_claim": 8}` |
| external-final | unclassified / external-national-comparison-report-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| external-final.v2 | unclassified / external-national-comparison-report-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| external-primary-comparison | cached_external_comparison / external-primary-contrast-result-v1 | 1 | `{"completed": 1}` | `{"measured_cached_comparison_claim": 1}` |
| external-primary-comparison | cached_external_comparison_plans / external-primary-contrast-plan-v1 | 1 | `{"not_reported": 1}` | `{"not_a_quality_measurement": 1}` |
| external-voxforge | external_source_evaluation / chosen-national-voxforge-result-v1 | 1 | `{"completed": 1}` | `{"measured_metric_claim": 1}` |
| external-voxforge | external_source_freeze / chosen-national-voxforge-freeze-v1 | 1 | `{"not_reported": 1}` | `{"not_a_quality_measurement": 1}` |
| final-detectors | unclassified / frozen-final-detector-report-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| full-label | unclassified / full-label-compatible-test-freeze-v1 | 6 | `{"not_reported": 6}` | `{"unclassified": 6}` |
| full-label | unclassified / full-label-deployment-choice-v1 | 3 | `{"not_reported": 3}` | `{"unclassified": 3}` |
| full-label | unclassified / full-label-plan-v1 | 3 | `{"not_reported": 3}` | `{"unclassified": 3}` |
| full-label | unclassified / full-label-runs-v1 | 3 | `{"not_reported": 3}` | `{"unclassified": 3}` |
| full-label | unclassified / unclassified-legacy | 18 | `{"completed": 18}` | `{"unclassified": 18}` |
| functional-pipeline | functional_pipeline_verification / functional-national-pipeline-verification-v1 | 1 | `{"verified_functional_only": 1}` | `{"not_a_quality_measurement": 1}` |
| fusion | unclassified / unclassified-legacy | 4 | `{"completed_diagnostic": 2, "refit_mismatch": 1, "refit_verified": 1}` | `{"unclassified": 4}` |
| infrastructure | allocated_process_attempts / allocated-research-stage-process-v1 | 22 | `{"not_reported": 22}` | `{"not_a_quality_measurement": 22}` |
| infrastructure | core_tests_and_reproduction / current-core-verification-v1 | 3 | `{"passed": 3}` | `{"not_a_quality_measurement": 3}` |
| infrastructure | core_tests_and_reproduction / legacy-core-test-reproduction | 4 | `{"failed": 1, "passed": 3}` | `{"not_a_quality_measurement": 4}` |
| infrastructure | core_tests_and_reproduction / model-free-pipeline-preparation-controls-v1 | 1 | `{"passed": 1}` | `{"not_a_quality_measurement": 1}` |
| infrastructure | functional_preparation / functional-staging-attempt-history-v1 | 1 | `{"not_reported": 1}` | `{"not_a_quality_measurement": 1}` |
| infrastructure | report_or_source_QA / selected-policy-source-review-v1 | 1 | `{"not_reported": 1}` | `{"not_a_quality_measurement": 1}` |
| infrastructure | runtime_diagnostics / mlx-mt-tokenizer-container-diagnosis-v1 | 1 | `{"reproduced": 1}` | `{"not_a_quality_measurement": 1}` |
| infrastructure | runtime_preflights / mlx-mt-tokenizer-flat-list-preflight-v1 | 1 | `{"passed": 1}` | `{"not_a_quality_measurement": 1}` |
| infrastructure | runtime_preflights / offline-opus-cache-preflight-v1 | 1 | `{"passed": 1}` | `{"not_a_quality_measurement": 1}` |
| infrastructure | synthetic_functional_smokes / mlx-mt-functional-generation-smoke-v1 | 1 | `{"completed": 1}` | `{"not_a_quality_measurement": 1}` |
| infrastructure | unclassified / actual-generic-asr-figure-qa-v1 | 1 | `{"passed": 1}` | `{"unclassified": 1}` |
| infrastructure | unclassified / asr-final-render-qa-v1 | 1 | `{"passed": 1}` | `{"unclassified": 1}` |
| infrastructure | unclassified / asr_text | 4 | `{"completed": 4}` | `{"unclassified": 4}` |
| infrastructure | unclassified / clean-core-reproduction-final-v1 | 1 | `{"passed": 1}` | `{"unclassified": 1}` |
| infrastructure | unclassified / committed-markdown-path-check-v1 | 1 | `{"passed_path_scope": 1}` | `{"unclassified": 1}` |
| infrastructure | unclassified / composite-pipeline-source-review-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| infrastructure | unclassified / ecapa-allocated-study-v1 | 3 | `{"completed": 2, "smoke_passed": 1}` | `{"unclassified": 3}` |
| infrastructure | unclassified / ecapa-development-computation-events-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| infrastructure | unclassified / ecapa-matched-development-comparison-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| infrastructure | unclassified / ecapa-optional-feasibility-v1 | 1 | `{"dependency_imports_passed_model_staged_not_loaded": 1}` | `{"unclassified": 1}` |
| infrastructure | unclassified / ecapa-output-qa-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| infrastructure | unclassified / english-final-render-attempt-v1 | 1 | `{"failed_schema_before_output": 1}` | `{"unclassified": 1}` |
| infrastructure | unclassified / english-final-render-qa-v1 | 1 | `{"passed": 1}` | `{"unclassified": 1}` |
| infrastructure | unclassified / external-final-render-attempt-v1 | 1 | `{"completed_layout_superseded": 1}` | `{"unclassified": 1}` |
| infrastructure | unclassified / external-final-render-qa-v1 | 1 | `{"passed": 1}` | `{"unclassified": 1}` |
| infrastructure | unclassified / final-detector-figure-QA-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| infrastructure | unclassified / isolated_python_wheel_environment | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| infrastructure | unclassified / metadata-only-detector-completion-snapshot-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| infrastructure | unclassified / model-free native campaign preparation | 1 | `{"passed_static_only": 1}` | `{"unclassified": 1}` |
| infrastructure | unclassified / model-free-composite-controls-v1 | 1 | `{"passed": 1}` | `{"unclassified": 1}` |
| infrastructure | unclassified / model-free-controller-controls-v1 | 1 | `{"passed": 1}` | `{"unclassified": 1}` |
| infrastructure | unclassified / model-free-core-suite-v1 | 2 | `{"passed": 2}` | `{"unclassified": 2}` |
| infrastructure | unclassified / model-free-watchdog-repeat-controls-v1 | 2 | `{"passed": 2}` | `{"unclassified": 2}` |
| infrastructure | unclassified / native-watchdog-v3-transition-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| infrastructure | unclassified / phones | 3 | `{"completed": 3}` | `{"unclassified": 3}` |
| infrastructure | unclassified / post-campaign-model-asset-integrity-v1 | 1 | `{"verified": 1}` | `{"unclassified": 1}` |
| infrastructure | unclassified / primary-source artifact metadata, not legal opinion | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| infrastructure | unclassified / public OPUS asset plan | 1 | `{"audited_before_weight_download": 1}` | `{"unclassified": 1}` |
| infrastructure | unclassified / public OPUS asset staging | 1 | `{"staged_all_files_hash_verified": 1}` | `{"unclassified": 1}` |
| infrastructure | unclassified / python-launcher-isolation-controls-v1 | 1 | `{"passed": 1}` | `{"unclassified": 1}` |
| infrastructure | unclassified / read-only-pretest-audit-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| infrastructure | unclassified / static queue identity and selected audio integrity preflight | 1 | `{"passed": 1}` | `{"unclassified": 1}` |
| infrastructure | unclassified / unclassified-legacy | 54 | `{"completed": 11, "completed_correctness_audit": 1, "failed": 1, "failed_cache_only_attempt": 1, "not_reported": 21, "passed": 7, "passed_preprocessing_only": 1, "passed_static_and_preprocessing_only": 1, "passed_static_only": 2, "probe_passed": 2, "quarantined_pending_cached_replay": 1, "replayed": 1, "sanitized_current_publication": 1, "staged_hash_verified": 1, "staged_verified": 2}` | `{"unclassified": 54}` |
| native-campaign | native_campaign_attempts / legacy-native-attempt | 11 | `{"completed": 10, "failed": 1}` | `{"not_a_quality_measurement": 11}` |
| open-set | unclassified / open-set-output-qa-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| open-set | unclassified / regional-label-holdout-confidence-v1 | 1 | `{"completed": 1}` | `{"unclassified": 1}` |
| pipelines | composite_pipeline_policies / verified-national-composite-pipeline-v1 | 1 | `{"not_reported": 1}` | `{"not_a_quality_measurement": 1}` |
| pipelines | copied_public_metadata / actual-conditional-english-dev-v1 | 3 | `{"completed": 3}` | `{"copied_metadata_not_a_new_quality_measurement": 3}` |
| pipelines | copied_public_metadata / asr-conditioning-plan-v1 | 1 | `{"not_reported": 1}` | `{"copied_metadata_not_a_new_quality_measurement": 1}` |
| pipelines | copied_public_metadata / asr-conditioning-protocol-v1 | 1 | `{"source-and-protocol-prepared-only": 1}` | `{"copied_metadata_not_a_new_quality_measurement": 1}` |
| pipelines | copied_public_metadata / asr-detector-binding-v1 | 1 | `{"not_reported": 1}` | `{"copied_metadata_not_a_new_quality_measurement": 1}` |
| pipelines | copied_public_metadata / audio-only-detector-map-v1 | 1 | `{"not_reported": 1}` | `{"copied_metadata_not_a_new_quality_measurement": 1}` |
| pipelines | copied_public_metadata / conditional-english-comparison-plan-v1 | 1 | `{"not_reported": 1}` | `{"copied_metadata_not_a_new_quality_measurement": 1}` |
| pipelines | copied_public_metadata / conditional-english-recipe-v1 | 3 | `{"not_reported": 3}` | `{"copied_metadata_not_a_new_quality_measurement": 3}` |
| pipelines | copied_public_metadata / conditional-english-selection-v1 | 1 | `{"not_reported": 1}` | `{"copied_metadata_not_a_new_quality_measurement": 1}` |
| pipelines | copied_public_metadata / controlled-asr-prompt-job-v1 | 1 | `{"completed": 1}` | `{"copied_metadata_not_a_new_quality_measurement": 1}` |
| pipelines | copied_public_metadata / controlled-asr-routing-v1 | 1 | `{"completed": 1}` | `{"copied_metadata_not_a_new_quality_measurement": 1}` |
| pipelines | copied_public_metadata / development-only-native-ASR-baselines | 1 | `{"not_reported": 1}` | `{"copied_metadata_not_a_new_quality_measurement": 1}` |
| pipelines | copied_public_metadata / english-comparison-protocol-v1 | 1 | `{"not_reported": 1}` | `{"copied_metadata_not_a_new_quality_measurement": 1}` |
| pipelines | copied_public_metadata / full-label-compatible-test-freeze-v1 | 1 | `{"not_reported": 1}` | `{"copied_metadata_not_a_new_quality_measurement": 1}` |
| pipelines | copied_public_metadata / portuguese-asr-dev-policy-freeze-v1 | 1 | `{"not_reported": 1}` | `{"copied_metadata_not_a_new_quality_measurement": 1}` |
| pipelines | copied_public_metadata / translation-study-custodian-v1 | 1 | `{"not_reported": 1}` | `{"copied_metadata_not_a_new_quality_measurement": 1}` |
| pipelines | copied_public_metadata / unclassified-legacy | 13 | `{"completed": 7, "frozen_before_quality_inspection": 1, "not_reported": 4, "prepared": 1}` | `{"copied_metadata_not_a_new_quality_measurement": 13}` |
| pipelines | derived_existing_evidence / verified-derived-asr-dev-evidence-v1 | 1 | `{"completed": 1}` | `{"derived_existing_evidence_not_a_new_quality_measurement": 1}` |
| pipelines | derived_existing_evidence / verified-derived-english-dev-evidence-v1 | 1 | `{"completed": 1}` | `{"derived_existing_evidence_not_a_new_quality_measurement": 1}` |
| qwen-asr-campaign | qwen_asr_campaign_attempts / qwen-asr-campaign-attempt-v1 | 3 | `{"completed": 3}` | `{"not_a_quality_measurement": 3}` |
| qwen-asr-campaign | unclassified / qwen-asr-campaign-preflight-failure-v1 | 1 | `{"failed_preflight": 1}` | `{"unclassified": 1}` |
| qwen-asr-campaign | unclassified / qwen-clean-launcher-transition-v1 | 1 | `{"metadata_equivalence_passed_before_model": 1}` | `{"unclassified": 1}` |
| qwen-asr-campaign | unclassified / qwen-preflight-metadata-diagnosis-v1 | 1 | `{"diagnosed_no_retry": 1}` | `{"unclassified": 1}` |
| selected-detectors | unclassified / selected-detector-summary-v1 | 1 | `{"completed": 1}` | `{"unclassified": 1}` |
| selections | unclassified / unclassified-legacy | 3 | `{"not_reported": 3}` | `{"unclassified": 3}` |
| tuning | unclassified / d36-cache-only-dev-v1 | 1 | `{"not_reported": 1}` | `{"unclassified": 1}` |
| tuning | unclassified / unclassified-legacy | 8 | `{"completed": 8}` | `{"unclassified": 8}` |

Recorded detector configuration IDs with completed metric claims: D01, D02, D03, D04, D05, D06, D07, D08, D09, D10, D11, D12, D13, D14, D15, D16, D17, D18, D19, D20, D21, D22, D23, D24, D25, D26, D27, D28, D29, D30, D31, D32, D33, D34, D35, D36, D37, D38. IDs are configurations across shared families, not independent foundation models; per-ID historical statuses remain in JSON.

## Interpretation and audit trail

Within every schema/namespace group, JSON also provides exact status strata by reported model/backend/condition/split/mode/method/duration/label budget. The CSV retains these dimensions so generic/predicted/oracle/wrong, DEV/TEST and model-specific ASR records remain distinguishable rather than pooled scientific comparisons.

The [record CSV](records.csv) gives every top-level record path, committed SHA, actual schema or explicit legacy signature, code/source commit, exact status and role. [Complete metadata tables](source-tables.json) preserve safe cohort/recipe descriptors and linked public reports; no linked file is followed. A producer-reported measured flag is a claim recorded from its pinned evidence, not independent validation of outputs or scientific correctness.

Repeated detector recipe signatures, byte-identical payloads and shared cohort descriptors are listed explicitly in JSON. Shared-cohort signatures require available comparable digest fields; absence is unknown, not evidence of independence. National/fine/broad tasks and label-budget/data-extension variants must not be pooled or added as new people. A repeated random seed or matched rerun does not add a detector configuration.

Exported evidence/sources paths are copied public metadata, regardless of a recognized execution schema inside their payload. Their exact statuses and payload classification remain visible, but they cannot add execution or scored-recipe claims. Unknown copied schemas remain explicitly unclassified at payload level. Verified derived DEV wrappers reproduce existing evidence; exported composite policies are freezes/configuration, not new model runs.

The cached external-primary contrast is one separately classified cached-head comparison with three nested frozen recipes on the same 830-clip cohort with contributor grouping. It performs no new frontend, fit or calibration and adds no detector configuration or independent validation cohort. Its matched original .8 recipes and the main full-label deployment challenge have different training budgets and must not be pooled.

Campaign attempts and queue/prompt wrappers often link the same underlying ASR study. Count them as provenance/process attempts, never again as independent measured methods. English all100 records list the reported/scored recipe count separately: one selected pipeline plus comparators is still one frozen cohort evaluation. Record counts cannot establish completed intended stages missing from Git. An unrun claim is included only when the producer explicitly records it.

Functional continuous-audio fixtures and fixture QC are preparation: finite samples, 65 seconds and expected chunk boundaries do not mean inference happened. Staging syntax errors, size guards, decoder-warning staging and sequential staging remain embedded history units, separate from top-level records and speech quality. Real functional inference requires its own recognized source-bound aggregate; source success alone supplies no accuracy reference.

Core test/reproduction counts are implementation controls. Keep failed setup/import attempts separate from code-regression failures, and preserve earlier failed reproduction records even after later passing suites. The historical empty-environment import failure is a nested setup attempt; unstructured error counts in narrative strings are not invented as structured test failures.

Unknown schemas or malformed JSON are explicitly unclassified, with file hash and reported status where available. They are not silently zero completed experiments or automatically failures. Add a producer signature before claiming their scientific meaning. No filenames imply completion, and prepared/frozen records with no status keep not_reported.

Regeneration requires the coordinator’s final-records authorization after all intended committed results finish:

```sh
PYTHONPATH=src .venv/bin/python scripts/completion_ledger.py --final-records-authorized
```
