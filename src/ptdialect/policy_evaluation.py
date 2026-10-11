"""Source-bound held-out Portuguese ASR and conditional English DEV/sealed evaluation.

No reference access/model work occurs on import. Generic English policies keep
using sealed_english; this separate branch requires a real conditional DEV win.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
import uuid

from . import english_batch_runtime as batch, sealed_english as seal, selected_asr_policy_runtime as speech
from .asr_study import asr_metrics,study_identity
from .benchmark import balanced_subset,benchmark_identity,validate_isolation
from .downstream import normalize_transcript,score_predictions
from .downstream_comparison import compare
from .io import digest,read_committed_json,read_jsonl,revision,utcnow,write_json,write_jsonl
from .native_quality_queue import sha

ENGLISH_PROTOCOL='configs/english-comparison-protocol.v1.json'
NATIONAL_DEV_DIGEST='5e84f46016c4b05a168fa054dd3537bc803b12a56b7c844c8e45f9f1ebcd7a7d'


def sources():return dict(speech.sources(),**{name:sha(Path(__file__).with_name(name)) for name in
    ('policy_evaluation.py','sealed_english.py','downstream.py','downstream_comparison.py','benchmark.py','io.py')})


def fresh(path):
    if Path(path).exists():raise FileExistsError('Immutable evidence exists; use a new output name')


def allocation(allowed):
    if not allowed:raise ValueError('Explicit sole-model allocation required before evaluation/audio access')


def binding(path):return {'path':str(path),'sha256':sha(path)}


def read_bound(item):
    value=read_committed_json(item['path'])
    if sha(item['path'])!=item['sha256']:raise ValueError('Committed scientific evidence changed')
    return value


def descriptor(rows):
    return dict(clips=len(rows),speakers=len({r['speaker_id'] for r in rows}),
                evaluation_digest=digest([r['id'] for r in rows]),audio_seconds=sum(r['duration'] for r in rows))


def asr_prediction_rows(rows,texts):
    if len(rows)!=len(texts) or any(not isinstance(text,str) for text in texts):raise ValueError('Incomplete ASR output; no partial quality')
    return [dict(id=r['id'],speaker_id=r['speaker_id'],label=r['label'],task='transcribe',prediction=text,
                 reference_pt=r['text'],reference_en=r.get('english'),english_provenance=r.get('english_provenance'))
            for r,text in zip(rows,texts)]


def asr_test_rows(manifest):
    records=read_jsonl(manifest);validate_isolation(records)
    rows=balanced_subset([r for r in records if r['split']=='test' and 3<=r['duration']<=10],10000,seed=42)
    if not rows or any(not normalize_transcript(r.get('text') or '').split() for r in rows):
        raise ValueError('Every fixed held-out ASR utterance requires a Portuguese reference with words')
    speech.clean_audio(rows)
    return records,rows


def prepare_asr_test(policy_file,output):
    fresh(output);snapshot=speech.snapshot(policy_file);context=speech.resolve(policy_file)
    manifest=context['plan']['manifest'];records,rows=asr_test_rows(manifest)
    result=dict(schema='selected-asr-test-plan-v1',created_at=utcnow(),code_commit=revision(),
        policy=binding(policy_file),policy_snapshot=snapshot,source_sha256=sources(),metric_versions=seal.versions(),
        manifest=manifest,manifest_sha256=sha(manifest),benchmark_identity=benchmark_identity(records),
        study_identity=study_identity(records),cohort=descriptor(rows),
        recipe={'split':'test','minimum_clip_seconds':3,'maximum_clip_seconds':10,'maximum_per_label':10000,
                'sampling_seed':42,'paired_bootstrap_resamples':1000,'bootstrap_seed':42,
                'compare_global_generic':True,'refit_calibration':False},model_run=False)
    write_json(output,result);return result


def asr_test_gate(plan_file):
    plan=read_committed_json(plan_file)
    expected={'split':'test','minimum_clip_seconds':3,'maximum_clip_seconds':10,'maximum_per_label':10000,
              'sampling_seed':42,'paired_bootstrap_resamples':1000,'bootstrap_seed':42,
              'compare_global_generic':True,'refit_calibration':False}
    if (plan.get('schema')!='selected-asr-test-plan-v1' or plan.get('source_sha256')!=sources()
            or plan.get('metric_versions')!=seal.versions() or plan.get('recipe')!=expected):
        raise ValueError('Committed actual-DEV-selected held-out ASR plan required')
    read_bound(plan['policy'])
    if speech.snapshot(plan['policy']['path'])!=plan['policy_snapshot']:
        raise ValueError('ASR policy/runtime changed before held-out reference access')
    return plan


def run_asr_test(plan_file,output,*,allocated_model=False):
    allocation(allocated_model);fresh(output);plan=asr_test_gate(plan_file)
    if sha(plan['manifest'])!=plan['manifest_sha256']:raise ValueError('Held-out ASR manifest changed')
    records,rows=asr_test_rows(plan['manifest'])
    if (benchmark_identity(records)!=plan['benchmark_identity'] or study_identity(records)!=plan['study_identity']
            or descriptor(rows)!=plan['cohort']):raise ValueError('Held-out ASR cohort/reference identity changed')
    seal.verify_audio(rows);clean=speech.clean_audio(rows)
    private=Path('.artifacts/selected-asr-tests')/uuid.uuid4().hex;private.mkdir(parents=True)
    result=dict(schema='actual-selected-asr-test-v1',status='running',split='test',plan=binding(plan_file),
        source_sha256=sources(),created_at=utcnow(),code_commit=revision(),private_output=str(private),
        quality_evaluated=False,no_reselection_or_calibration=True)
    write_json(output,result);started=time.monotonic()
    try:
        pt,actual=speech.transcribe_batch(clean,plan['policy']['path'],plan['policy_snapshot'],private/'selected',allocated_model=True)
        context=speech.resolve(plan['policy']['path']);runtime=context['plan']['runtime'][context['plan']['global_model']]
        if context['policy']['selected_policy']=='generic':generic=pt;baseline={'status':'reused_identical_generic_output'}
        else:generic,baseline=batch.speech_batch(clean,runtime['candidate'],runtime['snapshot'],private/'global')
        if len(pt)!=len(rows) or len(generic)!=len(rows):raise ValueError('Incomplete ASR comparison; no partial quality')
        chosen=asr_prediction_rows(rows,pt);global_rows=asr_prediction_rows(rows,generic)
        write_jsonl(private/'selected.jsonl',chosen);write_jsonl(private/'global.jsonl',global_rows)
        result['private_prediction_files']={'selected':binding(private/'selected.jsonl'),'global':binding(private/'global.jsonl')}
        result.update(status='completed',quality_evaluated=True,selected_runtime=actual,global_runtime=baseline,
            cohort=descriptor(rows),selected_asr_metrics=asr_metrics(chosen),global_asr_metrics=asr_metrics(global_rows),
            paired_selected_vs_global=compare(chosen,global_rows,resamples=1000,seed=42),
            interpretation='Fixed DEV-selected policy; held-out scores cannot change models/routes/prompts/temperature/threshold.')
    except Exception as exc:result.update(status='failed',error_type=type(exc).__name__,error=str(exc))
    result['wall_seconds']=time.monotonic()-started;write_json(output,result);return result


def english_spec(context,spec):
    if context['policy']['selected_policy']=='generic':raise ValueError('Use existing sealed_english for a generic DEV winner')
    if (context['plan']['cohort']['evaluation_digest']!=NATIONAL_DEV_DIGEST
            or context['plan']['wrong_label_order']!=['pt-BR','pt-PT']):
        raise ValueError('English upstream is predeclared NATIONAL BR/PT; regional policy cannot compete')
    global_asr=context['plan']['runtime'][context['plan']['global_model']]['candidate']
    canonical=batch.canonical_recipe(dict(global_asr=global_asr,english=spec,prompt=None,dialect_conditioning={'validated':False}))
    english=canonical['english']
    if english['type']=='text_mt':
        from .native_quality_queue import OPUS_REVISION
        if english['revision']!=OPUS_REVISION:raise ValueError('Predeclared OPUS revision required')
    elif english['type']=='direct_speech':
        expected=dict(context['plan']['runtime'][context['plan']['prompt_model']]['candidate'],task='translate')
        if english['candidate']!=expected:raise ValueError('Direct ST must use best NATIONAL generic-ASR Whisper, before English scores')
    return english


def prepare_english_recipe(policy_file,english_spec_file,output):
    fresh(output);context=speech.resolve(policy_file)
    spec=read_committed_json(english_spec_file);english=english_spec(context,spec)
    result=dict(schema='conditional-english-recipe-v1',asr_policy=binding(policy_file),policy_snapshot=speech.snapshot(policy_file),
        english=english,english_snapshot=batch.english_snapshot(english),
        english_spec=binding(english_spec_file),source_sha256=sources(),metric_versions=seal.versions(),
        created_at=utcnow(),code_commit=revision(),model_run=False,
        scope='Actual same conditional ASR policy on audio, then the stated English mechanism; generic English evidence cannot substitute.')
    write_json(output,result);return result


def recipe_gate(path):
    value=read_committed_json(path)
    if (value.get('schema')!='conditional-english-recipe-v1' or value.get('source_sha256')!=sources()
            or value.get('metric_versions')!=seal.versions()):raise ValueError('Committed unchanged conditional English recipe required')
    read_bound(value['asr_policy']);spec=read_bound(value['english_spec'])
    if (value['policy_snapshot'].get('selected_policy')=='generic'
            or speech.snapshot(value['asr_policy']['path'])!=value['policy_snapshot']
            or english_spec(speech.resolve(value['asr_policy']['path']),spec)!=value['english']
            or batch.english_snapshot(value['english'])!=value['english_snapshot']):
        raise ValueError('Actual conditional ASR/English runtime differs from its frozen recipe')
    return value


def prepare_english_plan(recipe_files,output,*,baseline_recipes=()):
    fresh(output);recipes={};protocol=read_committed_json(ENGLISH_PROTOCOL)
    if protocol.get('schema')!='english-comparison-protocol-v1':raise ValueError('Committed NATIONAL three-method English protocol required')
    for path in recipe_files:
        recipe=recipe_gate(path);key=digest(recipe['english'])
        if key in recipes:raise ValueError('Duplicate effective English mechanisms cannot select attractive repeats')
        recipes[key]=dict(binding(path),recipe=recipe)
    if len(recipes)!=3 or {v['recipe']['english']['type'] for v in recipes.values()}!={'text_mt','mlx_text_mt','direct_speech'}:
        raise ValueError('Predeclare exactly OPUS, MLX Qwen4B and best NATIONAL Whisper direct ST')
    if len({digest(v['recipe']['policy_snapshot']) for v in recipes.values()})!=1:
        raise ValueError('Every English candidate must share the same frozen conditional ASR')
    baselines=list(recipes)  # All three are predeclared selected/test comparators.
    for path in baseline_recipes:
        matches=[key for key,v in recipes.items() if Path(v['path']).resolve()==Path(path).resolve()]
        if len(matches)!=1:raise ValueError('Predeclared test baseline must be one planned actual DEV candidate')
    result=dict(schema='conditional-english-comparison-plan-v1',created_at=utcnow(),code_commit=revision(),
        recipes=recipes,baseline_recipe_ids=baselines,source_sha256=sources(),metric_versions=seal.versions(),
        english_protocol=binding(ENGLISH_PROTOCOL),
        custody=seal.custody(),selection_rule='DEV chrF++ descending, BLEU descending, lower selection_wall_seconds on exact ties',
        runtime_tie_scope='Same actually observed upstream Portuguese-ASR policy wall plus each actual English-stage wall; invocation wall retained separately. Shared ASR cost is not zeroed on reuse. Direct ST still supplies Portuguese separately for the dual-output pipeline.',
        model_run=False,sealed_test_opened=False)
    write_json(output,result);return result


def comparison_gate(path):
    plan=read_committed_json(path)
    if (plan.get('schema')!='conditional-english-comparison-plan-v1' or plan.get('source_sha256')!=sources()
            or plan.get('metric_versions')!=seal.versions() or plan.get('custody')!=seal.custody()):
        raise ValueError('Committed unchanged conditional English comparison/custody required')
    read_bound(plan['english_protocol'])
    if (len(plan.get('recipes',{}))!=3 or set(plan.get('baseline_recipe_ids',[]))!=set(plan['recipes'])
            or {v['recipe']['english']['type'] for v in plan['recipes'].values()}!={'text_mt','mlx_text_mt','direct_speech'}):
        raise ValueError('All three predeclared English candidates/test comparators required')
    for key,value in plan['recipes'].items():
        recipe=read_bound(value)
        if recipe_gate(value['path'])!=recipe or recipe!=value['recipe'] or digest(recipe['english'])!=key:
            raise ValueError('Predeclared English recipe identity changed')
    if len({digest(value['recipe']['policy_snapshot']) for value in plan['recipes'].values()})!=1:
        raise ValueError('English candidates cannot change the predeclared upstream ASR policy')
    return plan


def dev_asr(rows,recipe,comparison_file,private,*,reuse_asr_from=None):
    """Reuse only machine text bound by an already committed actual DEV report."""
    clean=speech.clean_audio(rows)
    if reuse_asr_from is None:
        texts,actual=speech.transcribe_batch(clean,recipe['asr_policy']['path'],recipe['policy_snapshot'],private/'asr',allocated_model=True)
        reused=None
    else:
        prior=read_committed_json(reuse_asr_from)
        if (prior.get('schema')!='actual-conditional-english-dev-v1' or prior.get('status')!='completed'
                or prior.get('quality_evaluated') is not True or prior.get('split')!='dev'
                or prior.get('comparison')!=binding(comparison_file) or prior.get('cohort')!=seal.descriptor(rows)
                or prior.get('recipe',{}).get('policy_snapshot')!=recipe['policy_snapshot']
                or prior.get('source_sha256')!=sources() or prior.get('metric_versions')!=seal.versions()):
            raise ValueError('ASR reuse requires committed actual same-policy same-cohort DEV evidence')
        item=prior['machine_asr']
        if sha(item['path'])!=item['sha256']:raise ValueError('Reusable machine ASR bytes changed')
        values=json.loads(Path(item['path']).read_text())
        if [r.get('id') for r in values]!=[r['id'] for r in rows] or any(set(r)!={'id','machine_asr'} or not isinstance(r['machine_asr'],str) for r in values):
            raise ValueError('Reusable ASR is not the exact ordered machine-only string list')
        texts=[r['machine_asr'] for r in values];actual=prior['actual_asr_policy_runtime'];reused=binding(reuse_asr_from)
    if (len(texts)!=len(rows) or actual.get('status')!='completed' or actual.get('clips')!=len(rows)
            or actual.get('policy_sha256')!=recipe['policy_snapshot']['policy_sha256']
            or actual.get('actual_conditional_decoding') is not True):
        raise ValueError('Actual same-policy complete conditional ASR required; generic evidence cannot substitute')
    cost=actual.get('wall_seconds')
    if isinstance(cost,bool) or not isinstance(cost,(int,float)) or not math.isfinite(cost) or cost<0:
        raise ValueError('Actual upstream ASR wall observation required for fair shared-cost tie rule')
    path=private/'machine-asr.json';write_json(path,[dict(id=r['id'],machine_asr=t) for r,t in zip(rows,texts)])
    return texts,actual,binding(path),reused


def run_english_dev(comparison_file,recipe_id,output,*,allocated_model=False,reuse_asr_from=None):
    allocation(allocated_model);fresh(output);plan=comparison_gate(comparison_file)
    if recipe_id not in plan['recipes']:raise ValueError('English DEV recipe outside predeclared comparison')
    recipe=plan['recipes'][recipe_id]['recipe'];rows=seal.dev_rows(plan['custody']);seal.verify_audio(rows)
    private=Path('.artifacts/conditional-english-dev')/uuid.uuid4().hex;private.mkdir(parents=True)
    result=dict(schema='actual-conditional-english-dev-v1',status='running',split='dev',recipe_id=recipe_id,
        comparison=binding(comparison_file),recipe=recipe,source_sha256=sources(),metric_versions=seal.versions(),
        cohort=seal.descriptor(rows),human_english_provenance_enabled=True,english_reference_rows=50,sealed_test_rows_accessed=0,
        created_at=utcnow(),code_commit=revision(),private_output=str(private),quality_evaluated=False)
    write_json(output,result);started=time.monotonic()
    try:
        clean=speech.clean_audio(rows)
        pt,actual,machine,reused=dev_asr(rows,recipe,comparison_file,private,reuse_asr_from=reuse_asr_from)
        english_started=time.monotonic()
        en,english=batch.english_batch(clean,pt,recipe['english'],recipe['english_snapshot'],private/'english')
        english_seconds=time.monotonic()-english_started
        predictions=seal.prediction_rows(rows,pt,en);write_jsonl(private/'predictions.jsonl',predictions)
        result['private_prediction_files']={'dev':binding(private/'predictions.jsonl')}
        result.update(status='completed',quality_evaluated=True,actual_asr_policy_runtime=actual,english_runtime=english,
            machine_asr=machine,reused_asr_from=reused,
            english_stage_wall_seconds=english_seconds,shared_asr_wall_seconds=actual['wall_seconds'],
            selection_wall_seconds=actual['wall_seconds']+english_seconds,
            cost_provenance='Same observed upstream Portuguese-ASR wall plus this actual English-stage wall; invocation wall separately includes caching/I/O/scoring. Dual-output direct ST also requires the upstream Portuguese ASR.',
            translation_metrics=score_predictions(predictions,english_references_human=True)['translation'],
            asr_metrics=asr_metrics(predictions),empty_translation_count=sum(not text.strip() for text in en))
    except Exception as exc:result.update(status='failed',error_type=type(exc).__name__,error=str(exc))
    result['wall_seconds']=time.monotonic()-started;write_json(output,result);return result


def verified_reports(plan,comparison_file,paths):
    reports={}
    for path in paths:
        report=read_committed_json(path);key=report.get('recipe_id');metric=report.get('translation_metrics',{})
        if (report.get('schema')!='actual-conditional-english-dev-v1' or report.get('status')!='completed'
                or report.get('split')!='dev' or report.get('quality_evaluated') is not True
                or report.get('comparison')!=binding(comparison_file) or key not in plan['recipes'] or key in reports
                or report.get('recipe')!=plan['recipes'][key]['recipe'] or report.get('source_sha256')!=sources()
                or report.get('metric_versions')!=seal.versions() or report.get('cohort')!=plan['custody']['aggregate']['dev50_view']
                or report.get('human_english_provenance_enabled') is not True or report.get('english_reference_rows')!=50
                or report.get('sealed_test_rows_accessed')!=0 or metric.get('n')!=50
                or not metric.get('bleu_signature') or not metric.get('chrf_signature')):
            raise ValueError('Require complete actual committed same-policy human-reference DEV50 results for every recipe')
        actual=report.get('actual_asr_policy_runtime',{})
        if (actual.get('status')!='completed' or actual.get('clips')!=50 or actual.get('actual_conditional_decoding') is not True
                or actual.get('policy_sha256')!=report['recipe']['policy_snapshot']['policy_sha256']):
            raise ValueError('Generic or incomplete ASR evidence cannot stand in for actual conditional DEV')
        machine=report.get('machine_asr',{})
        if not machine.get('path') or sha(machine['path'])!=machine.get('sha256'):
            raise ValueError('Actual shared machine-ASR bytes changed')
        for name in ('chrf_plus_plus','sacrebleu'):
            value=metric.get(name)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=100:
                raise ValueError('Invalid actual human-reference DEV score')
        wall=report.get('wall_seconds')
        if isinstance(wall,bool) or not isinstance(wall,(int,float)) or not math.isfinite(wall) or wall<0:raise ValueError('Missing actual DEV wall time')
        cost=report.get('selection_wall_seconds');upstream=report.get('shared_asr_wall_seconds');english=report.get('english_stage_wall_seconds')
        if (any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in (cost,upstream,english))
                or not math.isclose(cost,upstream+english,rel_tol=0,abs_tol=1e-9)):
            raise ValueError('Actual shared-ASR plus English-stage cost observation required')
        reports[key]=dict(binding(path),report=report)
    if set(reports)!=set(plan['recipes']):raise ValueError('All predeclared English candidates must finish; no subset/cherry-pick freeze')
    if len({r['report']['shared_asr_wall_seconds'] for r in reports.values()})!=1:
        raise ValueError('English candidates must reuse the same observed upstream ASR cost')
    if (len({r['report']['machine_asr']['sha256'] for r in reports.values()})!=1
            or len({digest(r['report']['actual_asr_policy_runtime']) for r in reports.values()})!=1):
        raise ValueError('English candidates must share the same actual ASR outputs and execution provenance')
    return reports


def english_winner(reports):
    return min(reports,key=lambda k:(-reports[k]['report']['translation_metrics']['chrf_plus_plus'],
        -reports[k]['report']['translation_metrics']['sacrebleu'],reports[k]['report']['selection_wall_seconds'],k))


def freeze_english(comparison_file,dev_reports,output):
    fresh(output);plan=comparison_gate(comparison_file);reports=verified_reports(plan,comparison_file,dev_reports);winner=english_winner(reports)
    allowed=[winner]+[key for key in plan['baseline_recipe_ids'] if key!=winner]
    result=dict(schema='conditional-english-selection-v1',frozen=True,created_at=utcnow(),code_commit=revision(),
        comparison=binding(comparison_file),source_sha256=sources(),metric_versions=seal.versions(),
        dev_reports={key:{k:v for k,v in item.items() if k!='report'} for key,item in reports.items()},
        selected_recipe_id=winner,test_recipe_ids=allowed,custody=plan['custody'],
        test_recipe={'split':'test','clips':100,'maximum_per_label':10000,'sampling_seed':42,
                     'bootstrap_resamples':1000,'bootstrap_seed':42,'mlx_mt_batch_size':50,'refit_calibration':False},
        actual_conditional_dev_evidence_required=True,sealed_test_opened=False)
    write_json(output,result);return result


def english_test_gate(selection_file):
    choice=read_committed_json(selection_file)
    expected={'split':'test','clips':100,'maximum_per_label':10000,'sampling_seed':42,
              'bootstrap_resamples':1000,'bootstrap_seed':42,'mlx_mt_batch_size':50,'refit_calibration':False}
    if (choice.get('schema')!='conditional-english-selection-v1' or choice.get('frozen') is not True
            or choice.get('source_sha256')!=sources() or choice.get('metric_versions')!=seal.versions()
            or choice.get('test_recipe')!=expected):raise ValueError('Committed actual-DEV conditional English selection required')
    read_bound(choice['comparison']);plan=comparison_gate(choice['comparison']['path'])
    for item in choice['dev_reports'].values():read_bound(item)
    reports=verified_reports(plan,choice['comparison']['path'],[v['path'] for v in choice['dev_reports'].values()])
    if set(reports)!=set(choice['dev_reports']):raise ValueError('Frozen DEV report/recipe mapping changed')
    selected=english_winner(reports);allowed=[selected]+[key for key in plan['baseline_recipe_ids'] if key!=selected]
    if (choice.get('selected_recipe_id')!=selected or choice.get('test_recipe_ids')!=allowed
            or choice.get('custody')!=plan['custody']):raise ValueError('Frozen conditional English winner/comparators/custody changed')
    return choice,plan


def run_english_test(selection_file,output,*,allocated_model=False):
    allocation(allocated_model);fresh(output);choice,plan=english_test_gate(selection_file)
    # The gate above must finish before any full150 hash/read, English TEST
    # references or audio. Existing custodian reader enforces exactly all100.
    rows=seal.test_rows(choice['custody']);seal.verify_audio(rows);clean=speech.clean_audio(rows)
    private=Path('.artifacts/conditional-english-test')/uuid.uuid4().hex;private.mkdir(parents=True)
    result=dict(schema='actual-conditional-english-test-v1',status='running',split='test',selection=binding(selection_file),
        created_at=utcnow(),code_commit=revision(),private_output=str(private),quality_evaluated=False,
        no_reselection_or_calibration=True,selected_recipe_id=choice['selected_recipe_id'],
        source_sha256=sources(),metric_versions=seal.versions(),cohort=seal.descriptor(rows),
        human_english_provenance_enabled=True,english_reference_rows=len(rows),sealed_test_rows_accessed=len(rows),
        private_prediction_files={})
    write_json(output,result);started=time.monotonic()
    try:
        recipe=plan['recipes'][choice['selected_recipe_id']]['recipe']
        pt,actual=speech.transcribe_batch(clean,recipe['asr_policy']['path'],recipe['policy_snapshot'],private/'asr',allocated_model=True)
        outputs={};runtime={}
        for key in choice['test_recipe_ids']:
            candidate=plan['recipes'][key]['recipe']
            en,meta=batch.english_batch(clean,pt,candidate['english'],candidate['english_snapshot'],private/key)
            outputs[key]=seal.prediction_rows(rows,pt,en);runtime[key]=meta
            write_jsonl(private/(key+'.jsonl'),outputs[key])
            result['private_prediction_files'][key]=binding(private/(key+'.jsonl'))
        # Genuine empty/capped model outputs remain; every frozen recipe must
        # complete before any whole-cohort score or model comparison is made.
        scores={key:dict(translation_metrics=score_predictions(value,english_references_human=True)['translation'],
                        empty_translation_count=sum(not row['translation'].strip() for row in value),english_runtime=runtime[key])
                for key,value in outputs.items()}
        selected=outputs[choice['selected_recipe_id']]
        result.update(status='completed',quality_evaluated=True,clips=len(rows),actual_asr_policy_runtime=actual,
            asr_metrics=asr_metrics(selected),results=scores,selected_confidence_intervals=seal.english_intervals(selected),
            paired_comparisons={key:compare(selected,outputs[key],resamples=1000,seed=42)
                                for key in choice['test_recipe_ids'] if key!=choice['selected_recipe_id']})
    except Exception as exc:result.update(status='failed',error_type=type(exc).__name__,error=str(exc))
    result['wall_seconds']=time.monotonic()-started;write_json(output,result);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('prepare-asr-test');p.add_argument('policy_file');p.add_argument('output')
    p=sub.add_parser('asr-test');p.add_argument('plan_file');p.add_argument('output');p.add_argument('--allocated-model',action='store_true')
    p=sub.add_parser('prepare-english-recipe');p.add_argument('policy_file');p.add_argument('english_spec_file');p.add_argument('output')
    p=sub.add_parser('prepare-english-plan');p.add_argument('recipe_files',nargs='+');p.add_argument('--output',required=True);p.add_argument('--baseline-recipes',nargs='*',default=[])
    p=sub.add_parser('english-dev');p.add_argument('comparison_file');p.add_argument('recipe_id');p.add_argument('output');p.add_argument('--allocated-model',action='store_true');p.add_argument('--reuse-asr-from')
    p=sub.add_parser('freeze-english');p.add_argument('comparison_file');p.add_argument('dev_reports',nargs='+');p.add_argument('--output',required=True)
    p=sub.add_parser('english-test');p.add_argument('selection_file');p.add_argument('output');p.add_argument('--allocated-model',action='store_true')
    args=vars(parser.parse_args());action=args.pop('action')
    result={'prepare-asr-test':prepare_asr_test,'asr-test':run_asr_test,'prepare-english-recipe':prepare_english_recipe,
            'prepare-english-plan':prepare_english_plan,'english-dev':run_english_dev,'freeze-english':freeze_english,'english-test':run_english_test}[action](**args)
    print(json.dumps({key:result[key] for key in ('schema','status','selected_recipe_id') if key in result},indent=2))
    if result.get('status')=='failed':raise SystemExit(2)


if __name__=='__main__':main()
