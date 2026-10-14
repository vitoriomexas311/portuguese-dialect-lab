"""Schema-aware committed record ledger; no quality recomputation or grand total."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def namespace(path):return str(Path(path).parent.relative_to('results')).split('/')[0]


def copied_evidence_path(path):
    """Exported public metadata copies are never additional executions."""
    parts=Path(path).parts
    return bool(parts and parts[0]=='results' and any(parts[i:i+2]==('evidence','sources') for i in range(1,len(parts)-2)))


def legacy_profile(path,value):
    """Exact producer signatures plus namespace; filenames never imply success."""
    ns=namespace(path);keys=set(value)
    if ns=='experiments' and {'run_id','method_id','evaluation_split','status'}<=keys:return 'legacy-detector-run'
    if ns=='active' and {'strategy','seed','rounds','simulation','status'}<=keys and isinstance(value['rounds'],list) and value['simulation'] is True:return 'legacy-active-simulation'
    if ns=='native-campaign' and {'campaign_id','stage','attempt','process','status','campaign_config_sha256'}<=keys:return 'legacy-native-attempt'
    if ns=='asr-queue' and {'job_id','queue_digest','model_inference_requested','status'}<=keys:return 'legacy-native-queue-envelope'
    if ns=='asr' and {'run_id','backend','model','task','condition','split','status'}<=keys:return 'legacy-asr-study'
    if {'selected_recipe_id','selection_sha256','selection_file','split','run_id','no_reselection_or_calibration','status'}<=keys:return 'legacy-generic-english-test'
    if ns=='infrastructure' and {'test_count','test_log_sha256','status'}<=keys and ({'source_commit','code_commit'}&keys):return 'legacy-core-test-reproduction'
    if {'input_audio_sha256','implementation_sha256','timestamp_kind','chunks','stage','status'}<=keys:return 'legacy-functional-inference'
    return None


def scalar(value):return value if value is None or isinstance(value,(str,int,float,bool)) else None


def complete_cached_external_comparison(value):
    recipes=value.get('methods')
    guard=value.get('watchdog');cleanup=guard.get('cleanup') if isinstance(guard,dict) else None
    return (value.get('status')=='completed' and value.get('quality_scored') is True and
        value.get('mode')!='smoke' and value.get('stage') not in {'smoke','probe'} and value.get('quality_evaluated') is not False and
        value.get('whole_cohort_clips')==830 and value.get('accounts')==92 and
        isinstance(recipes,dict) and set(recipes)=={'D38','D34','D11'} and
        all(isinstance(r,dict) and isinstance(r.get('closed_set_metrics'),dict) and bool(r['closed_set_metrics']) and
            isinstance(r.get('deployed_metrics'),dict) and bool(r['deployed_metrics']) for r in recipes.values()) and
        all(value.get(k) is False for k in ('policy_retrained','calibration_refitted','source_audio_opened','frontend_recomputed','selection_changed')) and
        isinstance(guard,dict) and guard.get('status')=='completed' and
        type(guard.get('process_exit_code')) is int and guard['process_exit_code']==0 and
        isinstance(cleanup,dict) and cleanup.get('complete') is True and guard.get('surviving_owned_pids')==[])


def quality_state(value,rule):
    status=value.get('status');mode=value.get('mode');stage=value.get('stage')
    if rule=='derivation':return 'derived_existing_evidence_not_a_new_quality_measurement'
    if rule in {'none','preparation','control','wrapper','freeze','policy'}:return 'not_a_quality_measurement'
    if status!='completed':return 'no_complete_quality_claim'
    if mode=='smoke' or stage in {'smoke','probe'} or value.get('quality_evaluated') is False:return 'unscored_or_explicitly_not_quality'
    if rule=='cached_external':return 'measured_cached_comparison_claim' if complete_cached_external_comparison(value) else 'completed_without_verified_quality_fields'
    if rule=='simulation':return 'completed_retrospective_simulation'
    if rule=='detector':return 'measured_metric_claim' if isinstance(value.get('metrics'),dict) and 'speaker_balanced_macro_f1' in value['metrics'] else 'completed_without_verified_quality_fields'
    if rule=='asr':return 'measured_metric_claim' if value.get('asr_metrics',{}).get('status')=='measured' else 'completed_without_verified_quality_fields'
    if rule=='selected_asr':return 'measured_metric_claim' if value.get('quality_evaluated') is True and value.get('selected_asr_metrics',{}).get('status')=='measured' else 'completed_without_verified_quality_fields'
    if rule=='english':return 'measured_metric_claim' if value.get('quality_evaluated') is True else 'completed_without_verified_quality_fields'
    if rule=='replay':return 'measured_replay_claim' if value.get('conditions',{}).get('predicted',{}).get('asr_metrics',{}).get('status')=='measured' else 'completed_without_verified_quality_fields'
    if rule=='external':return 'measured_metric_claim' if value.get('closed_set_metrics') and value.get('deployed_metrics') else 'completed_without_verified_quality_fields'
    return 'unclassified_quality_semantics'


def metadata(path,raw,profiles):
    checksum=hashlib.sha256(raw).hexdigest()
    try:value=json.loads(raw)
    except (json.JSONDecodeError,UnicodeDecodeError):value=None
    schema=value.get('schema') or value.get('kind') if isinstance(value,dict) else None
    profile=schema if isinstance(schema,str) and schema in profiles else legacy_profile(path,value) if isinstance(value,dict) and schema is None else None
    spec=profiles.get(profile,{});category=spec.get('category','unclassified');role=spec.get('role','unclassified')
    copied=copied_evidence_path(path)
    # Preserve payload schema/profile/status, but copy provenance outranks its
    # execution semantics. Unknown payloads remain explicitly unclassified.
    if copied:category='copied_public_metadata';role='metadata_copy'
    value=value if isinstance(value,dict) else {}
    status=value.get('status');status=status if isinstance(status,str) and status else 'not_reported'
    ns=namespace(path)
    row=dict(path=str(path),sha256=checksum,namespace=ns,declared_schema=scalar(schema),recognized_profile=profile,
        category=category,record_role=role,status=status,code_commit=scalar(value.get('code_commit')),
        record_origin='copied_metadata' if copied else 'committed_source_record',
        scientific_execution_eligible=role in {'execution','cached_comparison_execution'} and not copied,
        execution_mode=spec.get('execution_mode'),
        payload_schema_classification='recognized' if profile else 'unclassified',
        reported_source_commit=scalar(value.get('source_full_commit') or value.get('source_commit') or value.get('prepared_code_commit')),
        quality_state='copied_metadata_not_a_new_quality_measurement' if copied else quality_state(value,spec.get('quality','unknown')) if profile else 'unclassified',
        unclassified_reason=None if profile else 'Unknown explicit schema or no registered legacy producer signature; no completion inferred')
    allowed=('run_id','method_id','feature','detector_method','pool_seconds','clips','evaluation_clips','training_clips','model','backend','task','condition','split','evaluation_split','seed','condition_seconds','labeled_fraction',
             'benchmark_identity','study_identity','evaluation_digest','training_digest','campaign_id','stage','attempt','mode',
             'quality_evaluated','quality_status','model_run','model_loaded','inference_run','actual_inference_chunks','frozen','selection_changed',
             'completed_strings','requested_strings','corpus_or_references_opened','audio_or_references_opened',
             'actual_native_asr_calls','seconds','actual_native_metal_verified','empty_portuguese_chunks','empty_english_chunks',
             'reference_accuracy_available','word_timestamps_validated','model_policy_reselected',
             'quality_scored','whole_cohort_clips','accounts','pt_PT_accounts','source_audio_opened','frontend_recomputed','calibration_refitted','new_method_count',
             'policy_retrained','test_count','passed','failures','errors','exit_code','locked_distribution_matches','exact_distribution_matches')
    row['dimensions']={key:value[key] for key in allowed if key in value and scalar(value[key]) is not None}
    # Test counts in a fixed summary string are producer-reported, not guessed from a filename.
    if profile=='model-free-pipeline-preparation-controls-v1':
        lines=value.get('suite_summary',[]);matches=[re.fullmatch(r'Ran (\d+) tests in [\d.]+s',line) for line in lines if isinstance(line,str)]
        counts=[int(m.group(1)) for m in matches if m]
        if len(counts)==1:row['dimensions']['reported_unittest_count']=counts[0]
    cohort=value.get('cohort',{})
    if isinstance(cohort,dict):
        row['cohort_metadata']={k:cohort[k] for k in ('clips','rows','speakers','contributor_groups','benchmark_identity','study_identity','evaluation_digest','native_ordered_id_digest','sorted_id_digest') if k in cohort and scalar(cohort[k]) is not None}
    else:row['cohort_metadata']={}
    row['reported_substatuses']={key:scalar(value[key].get('status')) for key in ('process','guard','asr_metrics','translation_metrics') if isinstance(value.get(key),dict) and isinstance(value[key].get('status'),str)}
    row['reported_result_recipe_count']=None;row['scored_recipe_count_claim']=None
    if not copied and spec.get('quality')=='english' and value.get('split')=='test':
        recipes=value.get('results',value.get('recipes'))
        if isinstance(recipes,dict):
            row['reported_result_recipe_count']=len(recipes)
            if status=='completed' and value.get('quality_evaluated') is True:
                row['scored_recipe_count_claim']=sum(isinstance(v,dict) and isinstance(v.get('translation_metrics',{}).get('n'),int) and v['translation_metrics']['n']>0 for v in recipes.values())
    row['declared_test_recipe_count']=len(value['test_recipe_ids']) if isinstance(value.get('test_recipe_ids'),list) else len(value['test_recipes']) if isinstance(value.get('test_recipes'),dict) else None
    if not copied and spec.get('quality')=='cached_external':
        recipes=value.get('methods')
        row['reported_result_recipe_count']=len(recipes) if isinstance(recipes,dict) else None
        if complete_cached_external_comparison(value):row['scored_recipe_count_claim']=len(recipes)
    row['embedded_history_units']=[]
    if profile=='functional-staging-attempt-history-v1':
        row['embedded_history_units']=[dict(index=i+1,status=scalar(item.get('status')),code_commit=scalar(item.get('code_commit')),role='unscored_fixture_preparation') for i,item in enumerate(value.get('attempts',[])) if isinstance(item,dict)]
    if isinstance(value.get('earlier_setup_attempt'),dict):
        item=value['earlier_setup_attempt'];row['embedded_history_units'].append(dict(index='earlier_setup_attempt',status=scalar(item.get('status')),role='environment_setup_not_code_test_regression'))
    links=[]
    for key in ('asr_evidence','actual_asr_report','selection','policy','plan','comparison','reused_asr_from'):
        item=value.get(key);p=item.get('path') if isinstance(item,dict) else item
        if isinstance(p,str) and p.startswith('results/') and p.endswith('.json'):links.append(dict(field=key,path=p))
    row['linked_public_records']=links
    # Exact metadata signatures describe recipe/shared-data reuse, not proof of independence.
    dims=row['dimensions'];cohort_key={k:dims[k] for k in ('benchmark_identity','study_identity','evaluation_digest') if k in dims}
    cohort_key.update({k:v for k,v in row['cohort_metadata'].items() if k in ('benchmark_identity','study_identity','evaluation_digest','native_ordered_id_digest')})
    row['shared_cohort_signature']=digest(cohort_key) if any(k in cohort_key for k in ('evaluation_digest','native_ordered_id_digest')) else None
    recipe_keys=('benchmark_identity','evaluation_digest','training_digest','method_id','seed','condition_seconds','labeled_fraction','feature','estimator_parameters','feature_model_overrides','feature_revisions','feature_identities','feature_routing','feature_override_helper_sha256')
    recipe={k:value[k] for k in recipe_keys if k in value}
    row['detector_recipe_signature']=digest(recipe) if not copied and profile=='legacy-detector-run' and {'benchmark_identity','evaluation_digest','training_digest'}<=set(recipe) else None
    return row


def aggregate(rows):
    buckets=defaultdict(list)
    for row in rows:buckets[(row['namespace'],row['category'],row['recognized_profile'] or row['declared_schema'] or 'unclassified-legacy')].append(row)
    result=[]
    for (ns,category,schema),items in sorted(buckets.items()):
        strata=defaultdict(list)
        for row in items:
            dims={key:row['dimensions'][key] for key in ('model','backend','condition','split','evaluation_split','mode','method_id','condition_seconds','labeled_fraction') if key in row['dimensions']}
            strata[json.dumps(dims,sort_keys=True)].append(row)
        dimension_status_counts=[dict(dimensions=json.loads(key),status_counts=dict(sorted(Counter(r['status'] for r in values).items())),record_count=len(values)) for key,values in sorted(strata.items())]
        result.append(dict(namespace=ns,category=category,profile_or_schema=schema,record_count=len(items),dimension_status_counts=dimension_status_counts,
            status_counts=dict(sorted(Counter(r['status'] for r in items).items())),quality_state_counts=dict(sorted(Counter(r['quality_state'] for r in items).items())),
            reported_result_recipe_counts=[r['reported_result_recipe_count'] for r in items if r['reported_result_recipe_count'] is not None],
            reported_substatus_counts={key:dict(sorted(Counter(r['reported_substatuses'][key] for r in items if key in r['reported_substatuses']).items())) for key in sorted({key for r in items for key in r['reported_substatuses']})},
            embedded_history_status_counts=dict(sorted(Counter(u['status'] or 'not_reported' for r in items for u in r['embedded_history_units']).items()))))
    def repeated(key):
        groups=defaultdict(list)
        for row in rows:
            if row.get(key):groups[row[key]].append(row['path'])
        return {signature:paths for signature,paths in sorted(groups.items()) if len(paths)>1}
    methods=defaultdict(list)
    for row in rows:
        if row['recognized_profile']=='legacy-detector-run' and row['scientific_execution_eligible']:methods[row['dimensions']['method_id']].append(row)
    configuration_statuses={method:dict(recorded_status_counts=dict(sorted(Counter(r['status'] for r in values).items())),completed_metric_claim=any(r['quality_state']=='measured_metric_claim' for r in values)) for method,values in sorted(methods.items())}
    return dict(groups=result,detector_configuration_statuses=configuration_statuses,shared_cohort_records=repeated('shared_cohort_signature'),reused_detector_recipe_records=repeated('detector_recipe_signature'),byte_identical_records=repeated('sha256'))


def generate(config='configs/completion-ledger-profiles.v1.json',output='results/completion-ledger',*,final_records_authorized=False):
    if not final_records_authorized:raise ValueError('Source/fixtures only until coordinator signals final records finished; pass --final-records-authorized only then')
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    module_path=Path(__file__).resolve().relative_to(Path.cwd().resolve()).as_posix()
    if subprocess.check_output(['git','show','HEAD:'+module_path])!=Path(__file__).read_bytes():raise ValueError('Ledger module must match integrated committed source bytes')
    raw_config=subprocess.check_output(['git','show','HEAD:'+config]);config_value=json.loads(raw_config);profiles=config_value['profiles']
    paths=subprocess.check_output(['git','ls-files','-z','--','results'],text=True).split('\0')
    paths=[path for path in paths if path.endswith('.json') and not path.startswith(output.rstrip('/')+'/') and path not in config_value['excluded_derived_inputs']]
    rows=[metadata(path,subprocess.check_output(['git','show','HEAD:'+path]),profiles) for path in sorted(paths)]
    summary=aggregate(rows)
    report=dict(schema='committed-completion-ledger-v1',source_commit=source_commit,profiles_path=config,
        profiles_sha256=hashlib.sha256(raw_config).hexdigest(),generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Committed public JSON records only; no links/private data/models/audio/reference files followed or opened; no quality scores recomputed.',
        no_undifferentiated_grand_total=True,records=rows,**summary,
        interpretation='Record/status counts by homogeneous producer profile and namespace, not independent methods, datasets, runs or replications. Wrappers link underlying study records; plans/freezes/preparation/QA and smoke are not measured speech quality.')
    output=Path(output);output.mkdir(parents=True,exist_ok=True);(output/'source-tables.json').write_text(json.dumps(report,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
    fields=('path','sha256','namespace','declared_schema','recognized_profile','category','record_role','record_origin','scientific_execution_eligible','execution_mode','payload_schema_classification','status','code_commit','reported_source_commit','quality_state','reported_result_recipe_count','scored_recipe_count_claim','declared_test_recipe_count','dimensions_json','cohort_metadata_json')
    with (output/'records.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n');writer.writeheader();writer.writerows({key:(json.dumps(r['dimensions'],sort_keys=True) if key=='dimensions_json' else json.dumps(r['cohort_metadata'],sort_keys=True) if key=='cohort_metadata_json' else r[key]) for key in fields} for r in rows)
    markdown(report,output);return report


def markdown(report,output):
    lines=['# Campaign completion ledger: separate evidence units','',f"Source snapshot `{report['source_commit']}`; committed public records only. This is a status/provenance ledger, not quality ranking or independent-method count.",'',
        'No undifferentiated grand total is provided. Read each producer/namespace row separately: detector recipes/seeds/budgets, acquisition simulations, wrapper attempts, actual ASR studies, English evaluations/comparators, freezes, fixture preparation and implementation tests have different units. A status completed/passed may be unscored infrastructure. Missing status remains not_reported; unknown schema remains unclassified.','',
        '| Namespace | Category / producer profile | Records | Exact reported statuses | Quality semantics |','|---|---|---:|---|---|']
    for g in report['groups']:lines.append(f"| {g['namespace']} | {g['category']} / {g['profile_or_schema']} | {g['record_count']} | `{json.dumps(g['status_counts'],sort_keys=True)}` | `{json.dumps(g['quality_state_counts'],sort_keys=True)}` |")
    claimed=[method for method,value in report['detector_configuration_statuses'].items() if value['completed_metric_claim']]
    lines+=['','Recorded detector configuration IDs with completed metric claims: '+', '.join(claimed)+'. IDs are configurations across shared families, not independent foundation models; per-ID historical statuses remain in JSON.','', '## Interpretation and audit trail','',
        'Within every schema/namespace group, JSON also provides exact status strata by reported model/backend/condition/split/mode/method/duration/label budget. The CSV retains these dimensions so generic/predicted/oracle/wrong, DEV/TEST and model-specific ASR records remain distinguishable rather than pooled scientific comparisons.','',
        'The [record CSV](records.csv) gives every top-level record path, committed SHA, actual schema or explicit legacy signature, code/source commit, exact status and role. [Complete metadata tables](source-tables.json) preserve safe cohort/recipe descriptors and linked public reports; no linked file is followed. A producer-reported measured flag is a claim recorded from its pinned evidence, not independent validation of outputs or scientific correctness.','',
        'Repeated detector recipe signatures, byte-identical payloads and shared cohort descriptors are listed explicitly in JSON. Shared-cohort signatures require available comparable digest fields; absence is unknown, not evidence of independence. National/fine/broad tasks and label-budget/data-extension variants must not be pooled or added as new people. A repeated random seed or matched rerun does not add a detector configuration.','',
        'Exported evidence/sources paths are copied public metadata, regardless of a recognized execution schema inside their payload. Their exact statuses and payload classification remain visible, but they cannot add execution or scored-recipe claims. Unknown copied schemas remain explicitly unclassified at payload level. Verified derived DEV wrappers reproduce existing evidence; exported composite policies are freezes/configuration, not new model runs.','',
        'The cached external-primary contrast is one separately classified cached-head comparison with three nested frozen recipes on the same 830-clip cohort with contributor grouping. It performs no new frontend, fit or calibration and adds no detector configuration or independent validation cohort. Its matched original .8 recipes and the main full-label deployment challenge have different training budgets and must not be pooled.','',
        'Campaign attempts and queue/prompt wrappers often link the same underlying ASR study. Count them as provenance/process attempts, never again as independent measured methods. English all100 records list the reported/scored recipe count separately: one selected pipeline plus comparators is still one frozen cohort evaluation. Record counts cannot establish completed intended stages missing from Git. An unrun claim is included only when the producer explicitly records it.','',
        'Functional continuous-audio fixtures and fixture QC are preparation: finite samples, 65 seconds and expected chunk boundaries do not mean inference happened. Staging syntax errors, size guards, decoder-warning staging and sequential staging remain embedded history units, separate from top-level records and speech quality. Real functional inference requires its own recognized source-bound aggregate; source success alone supplies no accuracy reference.','',
        'Core test/reproduction counts are implementation controls. Keep failed setup/import attempts separate from code-regression failures, and preserve earlier failed reproduction records even after later passing suites. The historical empty-environment import failure is a nested setup attempt; unstructured error counts in narrative strings are not invented as structured test failures.','',
        'Unknown schemas or malformed JSON are explicitly unclassified, with file hash and reported status where available. They are not silently zero completed experiments or automatically failures. Add a producer signature before claiming their scientific meaning. No filenames imply completion, and prepared/frozen records with no status keep not_reported.','',
        'Regeneration requires the coordinator’s final-records authorization after all intended committed results finish:','',
        '```sh','PYTHONPATH=src .venv/bin/python scripts/completion_ledger.py --final-records-authorized','```','']
    (output/'README.md').write_text('\n'.join(lines))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',default='configs/completion-ledger-profiles.v1.json');parser.add_argument('--output',default='results/completion-ledger');parser.add_argument('--final-records-authorized',action='store_true');args=parser.parse_args();generate(args.config,args.output,final_records_authorized=args.final_records_authorized)
