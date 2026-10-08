"""Committed DEV-only English selection and source-bound all100 sealed evaluation.

No real selection is created or data/model opened by importing this module.
"""
from __future__ import annotations

import argparse
import collections
import importlib.metadata
import json
import math
from pathlib import Path
import time
import uuid

import numpy as np

from . import english_batch_runtime as batch
from .asr_study import asr_metrics,study_identity
from .benchmark import balanced_subset,benchmark_identity,validate_isolation
from .downstream import score_predictions
from .downstream_comparison import compare
from .io import digest,read_committed_json,read_jsonl,revision,utcnow,write_json,write_jsonl
from .native_quality_queue import sha

CUSTODIAN='results/data/covost-study-custodian.json'
PROTOCOL='results/data/covost-study-protocol.json'
DEV_VIEW='results/data/covost-dev-view.json'
SOURCES=('sealed_english.py','english_batch_runtime.py','selected_runtime.py','native_adapters.py',
         'cpp_runtime.py','nemo_runtime.py','qwen_asr.py','mlx_mt.py','mlx_mt_worker.py',
         'downstream.py','downstream_comparison.py','asr_study.py','benchmark.py','io.py')


def sources():return {name:sha(Path(__file__).with_name(name)) for name in SOURCES}

def versions():return {name:importlib.metadata.version(name) for name in ('numpy','jiwer','sacrebleu','torch','transformers')}


def custody(custodian=CUSTODIAN,protocol=PROTOCOL,dev_view=DEV_VIEW):
    aggregate=read_committed_json(custodian);rule=read_committed_json(protocol);dev=read_committed_json(dev_view)
    if (aggregate.get('schema')!='translation-study-custodian-v1' or not aggregate.get('input_bytes_unchanged')
            or aggregate.get('full_manifest_sha256')!=rule.get('study_manifest_sha256')
            or aggregate.get('dev_view_sha256')!=dev.get('dev_view_sha256')
            or not aggregate.get('dev50_all_fields_match_full') or not aggregate.get('dev50_membership_matches_full')):
        raise ValueError('Committed custodian/protocol/view identities disagree')
    test=aggregate['test100_balanced_subset_limit10000_seed42']
    if (aggregate['full150']['rows']!=150 or aggregate['full150']['split_counts']!={'dev':50,'test':100}
            or test['rows']!=100 or test['contributor_groups']!=100
            or test['pt_reference_complete']!=100 or test['english_reference_complete']!=100
            or test['english_provenance_complete']!=100 or not 3<=test['duration_min_seconds']<=test['duration_max_seconds']<=10):
        raise ValueError('Custodian does not attest the exact complete all100 3–10s test cohort')
    return {'aggregate':aggregate,'rule':rule,'dev_audit':dev,
            'paths':{'full':rule['study_manifest_path'],'dev':dev['path']},
            'evidence':{name:{'path':path,'sha256':sha(path)} for name,path in
                        [('custodian',custodian),('protocol',protocol),('dev_view',dev_view)]}}


def descriptor(rows):
    return {'rows':len(rows),'contributor_groups':len({r['speaker_id'] for r in rows}),
            'benchmark_identity':benchmark_identity(rows),'study_identity':study_identity(rows),
            'native_ordered_id_digest':digest([r['id'] for r in rows]),
            'sorted_id_digest':digest(sorted(r['id'] for r in rows)),
            'split_counts':dict(collections.Counter(r['split'] for r in rows)),
            'pt_reference_complete':sum(isinstance(r.get('text'),str) and bool(r['text'].strip()) for r in rows),
            'english_reference_complete':sum(isinstance(r.get('english'),str) and bool(r['english'].strip()) for r in rows),
            'english_provenance_complete':sum(bool(r.get('english_provenance')) for r in rows),
            'duration_min_seconds':min(r['duration'] for r in rows),'duration_max_seconds':max(r['duration'] for r in rows)}


def verify_descriptor(rows,expected):
    actual=descriptor(rows)
    for name,value in actual.items():
        if value!=expected[name]:raise ValueError('Frozen source/cohort identity differs: '+name)
    if any(r.get('start',0)!=0 or r.get('end') is not None for r in rows):
        raise ValueError('Whole-file evaluation cannot silently score segment references')


def dev_rows(custodian):
    path=Path(custodian['paths']['dev'])
    if sha(path)!=custodian['aggregate']['dev_view_sha256']:raise ValueError('Dev-only view bytes differ')
    rows=read_jsonl(path);validate_isolation(rows)
    verify_descriptor(rows,custodian['aggregate']['dev50_view'])
    return rows


def test_rows(custodian):
    """Called only after the committed actual DEV-selection gate succeeds."""
    path=Path(custodian['paths']['full'])
    if sha(path)!=custodian['aggregate']['full_manifest_sha256']:raise ValueError('Full150 study bytes differ')
    rows=read_jsonl(path);validate_isolation(rows)
    verify_descriptor(rows,custodian['aggregate']['full150'])
    test=[r for r in rows if r['split']=='test']
    if len(test)!=100 or any(not 3<=r['duration']<=10 for r in test):
        raise ValueError('All100 test clips must be retained and satisfy3–10s; no filtering/downsampling')
    chosen=balanced_subset(test,10000,42)
    verify_descriptor(chosen,custodian['aggregate']['test100_balanced_subset_limit10000_seed42'])
    if digest(sorted(r['speaker_id'] for r in test))!=custodian['rule']['test_group_digest']:
        raise ValueError('Frozen test contributor membership changed')
    if {r['speaker_id'] for r in test}&{r['speaker_id'] for r in rows if r['split']=='dev'}:
        raise ValueError('Development/test contributor overlap')
    return chosen


def verify_audio(rows):
    import soundfile as sf
    for row in rows:
        if sha(row['path'])!=row['audio_sha256'] or abs(sf.info(row['path']).duration-row['duration'])>.03:
            raise ValueError('Canonical test/dev audio bytes or whole-file duration changed')


def prediction_rows(records,pt,en):
    if len(pt)!=len(records) or len(en)!=len(records) or any(not isinstance(x,str) for x in pt+en):
        raise ValueError('Incomplete prediction lists cannot produce whole-cohort quality')
    return [dict(id=r['id'],speaker_id=r['speaker_id'],label=r['label'],task='transcribe',
                 prediction=p,translation=e,reference_pt=r['text'],reference_en=r['english'],
                 english_provenance=r['english_provenance']) for r,p,e in zip(records,pt,en)]


def evaluate_dev(recipe_file,output,*,custodian_file=CUSTODIAN):
    """Future allocated bridge: only the custodian DEV50 view is opened."""
    if Path(output).exists():raise FileExistsError('Use a fresh DEV report; preserve old evidence')
    recipe=batch.canonical_recipe(read_committed_json(recipe_file));data=custody(custodian_file)
    expected=batch.snapshots(recipe)  # Metadata/assets only, no neural model.
    rows=dev_rows(data);verify_audio(rows)
    run_id='english-dev-'+uuid.uuid4().hex;private=Path('.artifacts/english-dev')/run_id;private.mkdir(parents=True)
    result={'schema':'actual-english-dev-v1','run_id':run_id,'status':'running','split':'dev',
            'created_at':utcnow(),'code_commit':revision(),'recipe':recipe,'runtime_snapshots':expected,
            'source_sha256':sources(),'metric_versions':versions(),'cohort':descriptor(rows),
            'recipe_file':str(recipe_file),'recipe_sha256':sha(recipe_file),'private_output':str(private),
            'human_english_provenance_enabled':True,'english_reference_rows':50,'sealed_test_rows_accessed':0}
    write_json(output,result);started=time.monotonic()
    try:
        pt,asr=batch.speech_batch(rows,recipe['global_asr'],expected['asr'],private/'asr')
        en,english=batch.english_batch(rows,pt,recipe['english'],expected['english'],private/'english')
        predictions=prediction_rows(rows,pt,en);write_jsonl(private/'predictions.jsonl',predictions)
        result.update(status='completed',quality_evaluated=True,asr_runtime=asr,english_runtime=english,
                      translation_metrics=score_predictions(predictions,english_references_human=True)['translation'],
                      asr_metrics=asr_metrics(predictions),empty_translation_count=sum(not e.strip() for e in en))
    except Exception as exc:result.update(status='failed',quality_evaluated=False,error_type=type(exc).__name__,error=str(exc))
    result['wall_seconds']=time.monotonic()-started;write_json(output,result);return result


def verified_dev_reports(paths,data):
    reports={}
    for path in paths:
        r=read_committed_json(path)
        if (r.get('schema')!='actual-english-dev-v1' or r.get('status')!='completed' or r.get('split')!='dev'
                or r.get('quality_evaluated') is not True or r.get('human_english_provenance_enabled') is not True
                or r.get('english_reference_rows')!=50 or r.get('sealed_test_rows_accessed')!=0
                or r.get('cohort')!=data['aggregate']['dev50_view'] or r.get('source_sha256')!=sources()
                or r.get('metric_versions')!=versions()):
            raise ValueError('Selection requires actual complete committed matching DEV50 English evidence')
        recipe=batch.canonical_recipe(r['recipe'])
        if recipe!=r['recipe']:raise ValueError('DEV recipe was not canonical/generic')
        metric=r.get('translation_metrics',{})
        if (metric.get('n')!=50 or not isinstance(metric.get('bleu_signature'),str) or not metric['bleu_signature']
                or not isinstance(metric.get('chrf_signature'),str) or not metric['chrf_signature']):
            raise ValueError('DEV metrics must score all50 rows and preserve exact scorer signatures')
        for key in ('chrf_plus_plus','sacrebleu'):
            if isinstance(metric.get(key),bool) or not isinstance(metric.get(key),(int,float)) or not math.isfinite(metric[key]) or not 0<=metric[key]<=100:
                raise ValueError('DEV human-reference metrics are missing/nonfinite')
        if isinstance(r.get('wall_seconds'),bool) or not isinstance(r.get('wall_seconds'),(int,float)) or not math.isfinite(r['wall_seconds']) or r['wall_seconds']<0:raise ValueError('DEV runtime observation missing')
        key=digest(recipe)
        if key in reports:raise ValueError('Duplicate recipe reports cannot cherry-pick repeated DEV attempts')
        reports[key]={'path':str(path),'sha256':sha(path),'report':r}
    if not reports:raise ValueError('No actual DEV English evidence; no real freeze is possible')
    global_models={digest(r['report']['recipe']['global_asr']) for r in reports.values()}
    if len(global_models)!=1:raise ValueError('Freeze upstream global ASR first; compared English reports must share it')
    if len({digest(r['report']['runtime_snapshots']['asr']) for r in reports.values()})!=1:
        raise ValueError('Compared English DEV reports must share the exact global ASR runtime identity')
    return reports


def winner(reports):
    return min(reports,key=lambda key:(-reports[key]['report']['translation_metrics']['chrf_plus_plus'],
                                      -reports[key]['report']['translation_metrics']['sacrebleu'],
                                      reports[key]['report']['wall_seconds'],key))


def freeze(dev_reports,output,*,baseline_reports=(),custodian_file=CUSTODIAN):
    """Factory reads committed DEV metadata+custody only; never opens the full study."""
    output=Path(output)
    if output.exists():raise FileExistsError('Frozen selection must be a fresh file')
    data=custody(custodian_file);reports=verified_dev_reports(dev_reports,data);selected=winner(reports)
    comparison=[]
    for path in baseline_reports:
        keys=[k for k,v in reports.items() if Path(v['path']).resolve()==Path(path).resolve()]
        if len(keys)!=1:raise ValueError('Test comparator must be among actual matched DEV reports')
        if keys[0]!=selected and keys[0] not in comparison:comparison.append(keys[0])
    included=[selected]+comparison
    for key in included:
        r=reports[key]['report']
        if batch.snapshots(r['recipe'])!=r['runtime_snapshots']:
            raise ValueError('Selected actual runtime identity changed after DEV evaluation')
    recipe=reports[selected]['report']['recipe']
    evidence=[]
    for r in reports.values():
        path=Path(r['path']).resolve()
        if not path.is_relative_to(output.parent.resolve()):
            raise ValueError('Keep the frozen selection in the parent result directory of its DEV evidence')
        evidence.append(path.relative_to(output.parent.resolve()).as_posix())
    selection={'schema_version':1,'kind':'sealed-english-selection-v1','frozen':True,'created_at':utcnow(),
        'code_commit':revision(),'global_asr':recipe['global_asr'],'english':recipe['english'],'prompt':None,
        'dialect_conditioning':{'validated':False},'validation_evidence':evidence,
        'source_sha256':sources(),'metric_versions':versions(),'custody':data,
        'dev_reports':{key:{k:v for k,v in item.items() if k!='report'} for key,item in reports.items()},
        'selected_recipe_id':selected,'comparison_recipe_ids':comparison,
        'test_recipes':{key:{'recipe':reports[key]['report']['recipe'],'runtime_snapshots':reports[key]['report']['runtime_snapshots']} for key in included},
        'test_recipe':{'split':'test','expected_clips':100,'maximum_per_label':10000,'minimum_clip_seconds':3,
                       'maximum_clip_seconds':10,'sampling_seed':42,'speech_batch_calls':1,'mlx_mt_fixed_batch_size':50,
                       'bootstrap_resamples':1000,'bootstrap_seed':42,'prompt':None},
        'selection_rule':'DEV chrF++ descending, SacreBLEU descending, lower measured wall on exact metric ties; no test reselection',
        'sealed_test_opened':False}
    write_json(output,selection);return selection


def gate(selection_file):
    selection=read_committed_json(selection_file)
    expected={'split':'test','expected_clips':100,'maximum_per_label':10000,'minimum_clip_seconds':3,
              'maximum_clip_seconds':10,'sampling_seed':42,'speech_batch_calls':1,'mlx_mt_fixed_batch_size':50,
              'bootstrap_resamples':1000,'bootstrap_seed':42,'prompt':None}
    if (selection.get('schema_version')!=1 or selection.get('kind')!='sealed-english-selection-v1' or selection.get('frozen') is not True
            or selection.get('test_recipe')!=expected or selection.get('source_sha256')!=sources()
            or selection.get('metric_versions')!=versions() or selection.get('prompt') is not None):
        raise ValueError('Require the unchanged committed actual-DEV selection and fixed all100 test recipe')
    data=selection['custody']
    for name,item in data['evidence'].items():
        if sha(item['path'])!=item['sha256']:raise ValueError('Custodian evidence changed after freeze')
        read_committed_json(item['path'])
    current=custody(data['evidence']['custodian']['path'],data['evidence']['protocol']['path'],data['evidence']['dev_view']['path'])
    if current!=data:raise ValueError('Custody aggregates differ from the committed freeze')
    paths=[]
    for item in selection['dev_reports'].values():
        if sha(item['path'])!=item['sha256']:raise ValueError('DEV evidence changed after freeze')
        paths.append(item['path'])
    reports=verified_dev_reports(paths,data)
    if set(reports)!=set(selection['dev_reports']):raise ValueError('Frozen DEV report/recipe mapping changed')
    if winner(reports)!=selection['selected_recipe_id']:raise ValueError('Frozen winner differs from the predeclared DEV rule')
    chosen=reports[selection['selected_recipe_id']]['report']['recipe']
    if (selection.get('global_asr')!=chosen['global_asr'] or selection.get('english')!=chosen['english']
            or selection.get('dialect_conditioning')!={'validated':False}):
        raise ValueError('Top-level deployment policy differs from the actual DEV-selected test recipe')
    allowed=[selection['selected_recipe_id']]+selection['comparison_recipe_ids']
    if len(allowed)!=len(set(allowed)) or set(selection['test_recipes'])!=set(allowed):raise ValueError('Frozen test comparators differ')
    for key in allowed:
        if key not in reports or selection['test_recipes'][key]!={'recipe':reports[key]['report']['recipe'],'runtime_snapshots':reports[key]['report']['runtime_snapshots']}:
            raise ValueError('Test recipe/runtime differs from actual matching DEV evidence')
        if batch.snapshots(reports[key]['report']['recipe'])!=reports[key]['report']['runtime_snapshots']:
            raise ValueError('Actual selected runtime drifted before opening sealed references')
    return selection


def english_intervals(rows):
    # Exactly1000 fixed speaker-cluster bootstrap resamples; no parameter fitting.
    groups=collections.defaultdict(list)
    for row in rows:groups[row['speaker_id']].append(row)
    rng=np.random.default_rng(42);speakers=sorted(groups);samples={'chrf_plus_plus':[],'sacrebleu':[]}
    for _ in range(1000):
        resampled=[dict(row,task='translate') for speaker in rng.choice(speakers,len(speakers),replace=True) for row in groups[speaker]]
        metrics=score_predictions(resampled,english_references_human=True)['translation']
        for metric in samples:samples[metric].append(metrics[metric])
    return {metric:{'low':float(np.quantile(values,.025)),'high':float(np.quantile(values,.975)),
                    'unit':'speaker','resamples':1000,'seed':42} for metric,values in samples.items()}


def evaluate_test(selection_file,output):
    if Path(output).exists():raise FileExistsError('Use fresh sealed evidence; do not overwrite attempts')
    selection=gate(selection_file)  # Before full-file hashing/parsing or any test audio.
    run_id='english-test-'+uuid.uuid4().hex;private=Path('.artifacts/english-test')/run_id;private.mkdir(parents=True)
    result={'run_id':run_id,'status':'opening_frozen_test','split':'test','created_at':utcnow(),'code_commit':revision(),
            'selection_file':str(selection_file),'selection_sha256':sha(selection_file),'private_output':str(private),
            'selected_recipe_id':selection['selected_recipe_id'],'no_reselection_or_calibration':True}
    write_json(output,result);started=time.monotonic()
    try:
        rows=test_rows(selection['custody']);verify_audio(rows)
        keys=[selection['selected_recipe_id']]+selection['comparison_recipe_ids'];selected_recipe=selection['test_recipes'][keys[0]]
        pt,asr=batch.speech_batch(rows,selected_recipe['recipe']['global_asr'],selected_recipe['runtime_snapshots']['asr'],private/'asr')
        predictions={};results={}
        for key in keys:
            recipe=selection['test_recipes'][key]
            en,english=batch.english_batch(rows,pt,recipe['recipe']['english'],recipe['runtime_snapshots']['english'],private/key)
            predicted=prediction_rows(rows,pt,en);predictions[key]=predicted
            write_jsonl(private/f'{key}.jsonl',predicted)
            results[key]={'english_runtime':english,'empty_translation_count':sum(not e.strip() for e in en)}
        # No whole-cohort quality is computed until every frozen comparison output is complete.
        for key in keys:
            results[key]['translation_metrics']=score_predictions(predictions[key],english_references_human=True)['translation']
            if results[key]['translation_metrics'].get('n')!=100:
                raise ValueError('English scorer did not retain the entire frozen100 cohort')
        paired={key:compare([dict(r,task='translate') for r in predictions[keys[0]]],
                            [dict(r,task='translate') for r in predictions[key]],resamples=1000,seed=42) for key in keys[1:]}
        result.update(status='completed',quality_evaluated=True,clips=100,cohort=descriptor(rows),asr_runtime=asr,
                      asr_metrics=asr_metrics(predictions[keys[0]]),recipes=results,paired_comparisons=paired,
                      selected_english_intervals=english_intervals(predictions[keys[0]]),
                      human_english_provenance_enabled=True,bootstrap_resamples=1000,
                      interpretation='One frozen all100 study evaluation; empty/capped strings retained; no selection/calibration from these scores')
    except Exception as exc:result.update(status='failed',quality_evaluated=False,error_type=type(exc).__name__,error=str(exc))
    result['wall_seconds']=time.monotonic()-started;write_json(output,result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    dev=sub.add_parser('dev');dev.add_argument('recipe_file');dev.add_argument('output');dev.add_argument('--custodian-file',default=CUSTODIAN)
    seal=sub.add_parser('freeze');seal.add_argument('dev_reports',nargs='+');seal.add_argument('--output',required=True)
    seal.add_argument('--baseline-reports',nargs='*',default=[]);seal.add_argument('--custodian-file',default=CUSTODIAN)
    test=sub.add_parser('test');test.add_argument('selection_file');test.add_argument('output')
    args=vars(p.parse_args());command=args.pop('command')
    result=evaluate_dev(**args) if command=='dev' else freeze(**args) if command=='freeze' else evaluate_test(**args)
    print({key:result[key] for key in ('status','kind','clips','selected_recipe_id','error') if key in result})
    if result.get('status')=='failed':raise SystemExit(2)


if __name__=='__main__':main()
