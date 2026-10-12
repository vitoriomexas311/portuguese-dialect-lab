"""Offline serialized Qwen ASR smoke and matched DEV campaign; no test decoding."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid

from . import native_campaign as journal, native_campaign_watchdog as watchdog, qwen_asr
from .asr_study import asr_metrics, study_identity
from .benchmark import benchmark_identity, validate_isolation
from .io import digest, read_committed_json, read_jsonl, revision, utcnow, write_json
from .native_quality_queue import COHORTS, cohort_identity, selected, sha, versions
from .selected_runtime import asr_pins
from .python_environment import child_environment,isolated_python_environment

LIMIT=10*1024**3
STAGES=('smoke','national-dev','fine5-dev')
SOURCES=('qwen_asr_campaign.py','qwen_asr_study.py','qwen_asr.py','mlx_asr_runtime.py',
         'mlx_runtime.py','mlx_features.py','features.py','benchmark.py','asr_study.py',
         'native_campaign.py','native_campaign_watchdog.py','selected_runtime.py','python_environment.py')


def sources():return {name:sha(Path(__file__).with_name(name)) for name in SOURCES}


@isolated_python_environment
def assets():
    """Hash local files and describe the isolated environment without importing MLX."""
    identity=qwen_asr.identity()
    environment,model,audit=qwen_asr.settings()
    evidence=read_committed_json(audit)
    for item in evidence['files']:
        path=model/item['name']
        if path.stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:
            raise ValueError('Pinned local Qwen asset changed: '+item['name'])
    return dict(identity=identity,typed_pins=asr_pins(identity),environment=str(environment),
                model_directory=str(model),staging_evidence=audit.relative_to(Path.cwd().resolve()).as_posix(),staging_sha256=sha(audit))


def smoke_rows(records):
    rows=sorted((r for r in records if r['split']=='train' and 3<=r['duration']<=10),
                key=lambda r:(-r['duration'],r['id']))[:2]
    if len(rows)!=2:raise ValueError('Training smoke requires two3–10s clips')
    return rows


def selection(config,stage):
    name='national' if stage=='smoke' else stage.removesuffix('-dev')
    records=read_jsonl(config['cohorts'][name]['manifest']);validate_isolation(records)
    return records,smoke_rows(records) if stage=='smoke' else selected(records)


def prepare(output):
    if Path(output).exists():raise FileExistsError('Prepare a new immutable campaign file')
    cohorts={name:cohort_identity(path) for name,path in COHORTS.items()}
    records=read_jsonl(cohorts['national']['manifest']);smoke=smoke_rows(records)
    if any(r.get('start',0)!=0 or r.get('end') is not None for r in smoke):
        raise ValueError('Smoke requires whole files, not silently ignored segments')
    result=dict(schema='qwen-asr-campaign-v1',created_at=utcnow(),prepared_code_commit=revision(),
        sources=sources(),package_versions=versions(),assets=assets(),cohorts=cohorts,stages=list(STAGES),
        smoke=dict(clips=2,split='train',evaluation_digest=digest([r['id'] for r in smoke]),
                   audio_sha256=[r['audio_sha256'] for r in smoke],selection='two longest eligible training files, ID tie-break; no quality inspection',
                   outer_timeout_seconds=360,inner_timeout_seconds=300,rss_abort_bytes=LIMIT),
        dev=dict(maximum_per_label=50,outer_timeout_seconds=1900,existing_inner_timeout_seconds=2700,
                 rss_abort_bytes=LIMIT,decode='existing fixed generic Portuguese float16 MLX; fresh empty context;256 max new tokens'),
        inference_run=False,execution='explicit sole-model allocation; one attempt/process at a time; commit every attempt before next stage',
        timeout_note='Outer DEV supervisor aborts at31m40s, before the unchanged inner45m cap; per-stage estimate is a conservative limit, not measured ASR throughput.',
        privacy='Private audio, hypotheses and worker progress stay local; public metadata/metrics only',
        sealed_test_access=False)
    write_json(output,result);return result


def committed_config(path):
    config=read_committed_json(path)
    if (config.get('schema')!='qwen-asr-campaign-v1' or config.get('sources')!=sources()
            or config.get('package_versions')!=versions() or config.get('stages')!=list(STAGES)):
        raise ValueError('Committed Qwen campaign source/package/stage identity drift')
    if config['assets']!=assets():raise ValueError('Qwen offline checkpoint/runtime identity drift')
    if config['cohorts']!={name:cohort_identity(path) for name,path in COHORTS.items()}:
        raise ValueError('Qwen matched DEV manifest/cohort identity drift')
    _,smoke=selection(config,'smoke')
    if (config['smoke']['evaluation_digest']!=digest([r['id'] for r in smoke])
            or config['smoke']['audio_sha256']!=[r['audio_sha256'] for r in smoke]
            or config['smoke']['outer_timeout_seconds']!=360 or config['smoke']['inner_timeout_seconds']!=300
            or config['dev']['outer_timeout_seconds']!=1900 or config['dev']['existing_inner_timeout_seconds']!=2700
            or config['dev']['maximum_per_label']!=50
            or any(config[k]['rss_abort_bytes']!=LIMIT for k in ('smoke','dev'))):
        raise ValueError('Qwen immutable resource/smoke/sampling recipe differs')
    return config


def verify_study(config,stage,path):
    """Only complete exact actual-Metal output is quality-ready, including empty strings."""
    report=json.loads(Path(path).read_text());records,expected=selection(config,stage)
    expected_status='smoke_passed' if stage=='smoke' else 'completed'
    expected_split='train' if stage=='smoke' else 'dev'
    if (report.get('status')!=expected_status or report.get('split')!=expected_split
            or report.get('model')!='qwen3-asr-0.6b' or report.get('backend')!='mlx-qwen3-asr/metal'
            or report.get('task')!='transcribe' or report.get('condition')!='generic' or report.get('translator') is not None
            or report.get('runtime_identity')!=config['assets']['identity']
            or report.get('benchmark_identity')!=benchmark_identity(records) or report.get('study_identity')!=study_identity(records)
            or report.get('clips')!=len(expected) or report.get('evaluation_digest')!=digest([r['id'] for r in expected])):
        raise ValueError('Qwen study failed the exact committed stage/identity/cohort gate')
    private=Path(report['private_output']);native=json.loads((private/'batch/result.json').read_text())
    guard=native.get('worker_guard') or {};progress=native.get('worker_progress') or {}
    if (native.get('status')!='completed' or native.get('identity')!=config['assets']['identity']
            or native.get('requested_clips')!=len(expected) or native.get('completed_clips')!=len(expected)
            or native.get('cached_clips')!=0 or native.get('computed_clips')!=len(expected)
            or guard.get('exit_code')!=0 or guard.get('reason') is not None
            or guard.get('sampled_peak_rss_bytes',LIMIT+1)>LIMIT or progress.get('status')!='completed'
            or not 0<progress.get('metal_peak_allocated_bytes',0)<=LIMIT):
        raise ValueError('Qwen stage lacks complete uncached pinned actual-Metal resource proof')
    rows=read_jsonl(private/'predictions.jsonl');outputs=native.get('predictions',[])
    ids=[r['id'] for r in expected]
    if ([r['id'] for r in rows]!=ids or [r.get('id') for r in outputs]!=ids
            or len(outputs)!=len(expected) or any(not isinstance(r.get('text'),str) for r in outputs)
            or [r.get('prediction') for r in rows]!=[r['text'] for r in outputs]):
        raise ValueError('Qwen actual transcript count/order/type differs from all requested audio')
    for row,record in zip(rows,expected):
        if any(row.get(k)!=record.get(v) for k,v in (('reference_pt','text'),('speaker_id','speaker_id'),('label','label'))):
            raise ValueError('Qwen study reference/group provenance changed')
    if stage!='smoke' and asr_metrics(rows)!=report.get('asr_metrics'):
        raise ValueError('Qwen quality score differs from actual complete hypotheses')
    if stage=='smoke' and report.get('asr_metrics',{}).get('status')!='unmeasured':
        raise ValueError('Training smoke must not become an ASR quality comparison')
    return report,dict(worker_guard=guard,metal_peak_allocated_bytes=progress['metal_peak_allocated_bytes'],
        actual_predictions_sha256=sha(private/'predictions.jsonl'),actual_worker_result_sha256=sha(private/'batch/result.json'),
        empty_hypotheses=sum(not r['text'].strip() for r in outputs),
        truncated_hypotheses=sum(bool(r.get('truncated')) for r in outputs),
        load_seconds=progress.get('model_load_seconds'),inference_seconds=progress.get('inference_seconds'))


def reports():return {p.as_posix() for p in Path('results/asr').glob('*.json')}


def execute(config,state,state_path,stage,allocation_tag):
    number=sum(a['stage']==stage for a in state['attempts'])+1
    private=state_path.parent/f'{stage}-attempt-{number:02d}-{uuid.uuid4().hex[:8]}'
    private.mkdir(parents=True,exist_ok=False);before=reports()
    attempt=dict(stage=stage,number=number,status='running',private_output=str(private),
        watchdog_checkpoint=str(private/'watchdog.json'),before_reports=sorted(before),committed=False)
    state['attempts'].append(attempt);write_json(state_path,state)
    event=dict(schema='qwen-asr-campaign-attempt-v1',campaign_id=state['campaign_id'],stage=stage,attempt=number,
        created_at=utcnow(),code_commit=revision(),config_sha256=state['config_sha256'],allocation_tag=allocation_tag,
        status='failed',private_output=str(private),process={'status':'not_started'})
    try:
        name='national' if stage=='smoke' else stage.removesuffix('-dev')
        command=[sys.executable,'-m','ptdialect.qwen_asr_study','--manifest',config['cohorts'][name]['manifest'],
                 '--mode','smoke' if stage=='smoke' else 'dev','--limit-per-label','50',
                 '--output-root',str(private/'studies'),'--evidence-root','results/asr']
        pinned=config['assets']
        env=dict(child_environment(),PYTHONNOUSERSITE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
            TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
            PTDIALECT_MLX_VENV=pinned['environment'],PTDIALECT_QWEN_MODEL_DIR=pinned['model_directory'],
            PTDIALECT_QWEN_AUDIT=str(Path(pinned['staging_evidence']).resolve()))
        budget=config['smoke' if stage=='smoke' else 'dev']
        # Shared native lock prevents this controller from overlapping a native
        # ASR process; canonical Torch jobs remain separately coordinator-owned.
        with Path('.artifacts/native-quality-queue.lock').open('a+') as model_lock:
            fcntl.flock(model_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with (private/'stdout.log').open('w') as out,(private/'stderr.log').open('w') as err:
                event['process']=watchdog.run(command,out,err,environment=env,
                    timeout_seconds=budget['outer_timeout_seconds'],rss_limit_bytes=budget['rss_abort_bytes'],
                    checkpoint=attempt['watchdog_checkpoint'])
        if event['process']['status']!='completed' or event['process']['process_exit_code']!=0:
            raise RuntimeError('Bounded Qwen stage failed; no complete quality result accepted')
        added=sorted(reports()-before)
        if len(added)!=1:raise ValueError('One fresh Qwen study report required per attempt')
        report,proof=verify_study(config,stage,added[0])
        event.update(status='completed',asr_evidence=added[0],asr_run_id=report['run_id'],actual_execution=proof,
                     quality_status='unmeasured_training_smoke' if stage=='smoke' else 'measured_complete_dev')
    except Exception as exc:event.update(error_type=type(exc).__name__,error=str(exc))
    public=Path('results/qwen-asr-campaign')/state['campaign_id']/f'{stage}-attempt-{number:02d}-{uuid.uuid4().hex[:8]}.json'
    write_json(public,event);files=sorted(reports()-before)+[public.as_posix()]
    attempt.update(status=event['status'],event=public.as_posix(),files={p:sha(p) for p in files})
    write_json(state_path,state);journal.ensure_commit(attempt);write_json(state_path,state)
    return event


def run(config_file,campaign_id,*,max_stages=1,retry_failed=False,allocated_model=False,allocation_tag=''):
    if not allocated_model or not allocation_tag.strip():raise ValueError('Explicit sole-model allocation and tag required')
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,60}',campaign_id) or not 1<=max_stages<=3:
        raise ValueError('Short lowercase campaign ID and1–3 bounded stages required')
    if not subprocess.check_output(['git','branch','--show-current'],text=True).strip().startswith('codex/'):
        raise ValueError('Use an isolated codex/ branch')
    config=committed_config(config_file)
    root=Path('.artifacts/qwen-asr-campaigns')/campaign_id;root.mkdir(parents=True,exist_ok=True);state_path=root/'state.json'
    with Path('.artifacts/qwen-asr-campaign.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=json.loads(state_path.read_text()) if state_path.exists() else dict(campaign_id=campaign_id,config_sha256=sha(config_file),attempts=[])
        if state['config_sha256']!=sha(config_file):raise ValueError('Resume requires exact original committed config')
        for attempt in state['attempts']:
            if attempt['status']=='running':raise ValueError('Interrupted attempt requires metadata-only recover before retry')
            if not attempt.get('committed'):journal.ensure_commit(attempt);write_json(state_path,state)
            for path,expected in attempt['files'].items():
                if sha(path)!=expected:raise ValueError('Committed attempt evidence changed')
        count=0
        for stage in STAGES:
            committed_config(config_file)
            previous=journal.latest(state,stage)
            if previous and previous['status']=='completed':continue
            if previous and not retry_failed:raise ValueError('Failed attempt requires explicit retry after inspection')
            event=execute(config,state,state_path,stage,allocation_tag);count+=1
            print(json.dumps(dict(stage=stage,status=event['status'],commit=journal.latest(state,stage).get('commit'))),flush=True)
            if event['status']!='completed' or count>=max_stages:break
        return state


def recover(config_file,campaign_id):
    committed_config(config_file)
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,60}',campaign_id):raise ValueError('Invalid campaign ID')
    path=Path('.artifacts/qwen-asr-campaigns')/campaign_id/'state.json';state=json.loads(path.read_text())
    if state['config_sha256']!=sha(config_file):raise ValueError('Recovery requires immutable original config')
    with Path('.artifacts/qwen-asr-campaign.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for attempt in state['attempts']:
            if attempt['status']!='running':continue
            checkpoint=Path(attempt['watchdog_checkpoint'])
            if checkpoint.exists() and watchdog.live_recorded(json.loads(checkpoint.read_text())):
                raise ValueError('Recorded owned descendants still live; no recovery or next model')
            event=dict(schema='qwen-asr-campaign-attempt-v1',campaign_id=campaign_id,stage=attempt['stage'],
                attempt=attempt['number'],status='failed',code_commit=revision(),created_at=utcnow(),
                quality_status='unaccepted_interrupted_attempt',private_output=attempt['private_output'],
                reason='Interrupted supervisor; no successful cleanup or whole-cohort quality inferred; explicit allocated retry required.')
            public=Path('results/qwen-asr-campaign')/campaign_id/f"{attempt['stage']}-recovered-{uuid.uuid4().hex[:8]}.json"
            write_json(public,event);files=sorted(reports()-set(attempt['before_reports']))+[public.as_posix()]
            attempt.update(status='failed',event=public.as_posix(),files={p:sha(p) for p in files})
            write_json(path,state);journal.ensure_commit(attempt);write_json(path,state)
    return state


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('prepare');p.add_argument('output')
    p=sub.add_parser('run');p.add_argument('config_file');p.add_argument('campaign_id');p.add_argument('--max-stages',type=int,default=1)
    p.add_argument('--retry-failed',action='store_true');p.add_argument('--allocated-model',action='store_true');p.add_argument('--allocation-tag',default='')
    p=sub.add_parser('recover');p.add_argument('config_file');p.add_argument('campaign_id')
    args=vars(parser.parse_args());action=args.pop('action');{'prepare':prepare,'run':run,'recover':recover}[action](**args)


if __name__=='__main__':main()
