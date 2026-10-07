"""Resumable serial native campaign: immutable attempts, resource watchdogs, granular commits."""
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

from . import native_campaign_watchdog as watchdog, native_quality_queue as queue
from .io import digest, read_committed_json, read_jsonl, revision, utcnow, write_json

LIMIT = 10 * 1024 ** 3


def training_clip(manifest):
    rows = sorted((r for r in read_jsonl(manifest) if r['split']=='train' and 3 <= r['duration'] <= 10
                   and not r.get('start',0) and r.get('end') is None),key=lambda r:r['id'])
    if not rows:raise ValueError('No eligible whole training clip for the infrastructure probe')
    return rows[0]


def clip_identity(row):
    return {'id_hash':digest(row['id']),'audio_sha256':row['audio_sha256'],
            'duration':row['duration'],'split':'train','selection':'first eligible ID sorted lexically, without quality inspection'}


def prepare(output, native_plan='configs/native-asr-dev.v1.json'):
    if Path(output).exists():raise FileExistsError('Create a new campaign version; do not overwrite plans')
    plan=read_committed_json(native_plan)
    if (plan.get('kind')!='development-only-native-ASR-baselines' or plan['code_sources']!=queue.sources()
            or plan['package_versions']!=queue.versions()):
        raise ValueError('Use the committed, unchanged native baseline queue')
    manifest=plan['cohorts']['national']['manifest']; row=training_clip(manifest)
    result={'kind':'resumable-native-quality-campaign','created_at':utcnow(),'prepared_code_commit':revision(),
            'native_plan':native_plan,'native_plan_sha256':queue.sha(native_plan),
            'source_sha256':{'native_campaign.py':queue.sha(__file__),
                             'native_campaign_watchdog.py':queue.sha(watchdog.__file__)},
            'probe_manifest':manifest,'probe_manifest_sha256':queue.sha(manifest),'probe_clip':clip_identity(row),
            'probe':{'model':'large-v3','device':'metal','beam_size':5,'task':'transcribe','threads':4,
                     'outer_timeout_seconds':180,'native_timeout_seconds':180,'rss_abort_bytes':LIMIT,
                     'quality_metrics':'not_run; training infrastructure only'},
            'generic':{'job_ids':[r['id'] for r in plan['jobs']],'outer_timeout_seconds':3700,
                       'native_batch_timeout_seconds':3600,'rss_abort_bytes':LIMIT},
            'retry_policy':'explicit retry of last failed/interrupted attempt; all old evidence retained',
            'commit_policy':'metadata-only owned results committed after every attempt before another model starts',
            'inference_run':False}
    write_json(output,result);return result


def committed_config(path):
    config=read_committed_json(path)
    if config.get('kind')!='resumable-native-quality-campaign':raise ValueError('Unknown campaign kind')
    directory=Path(__file__).parent
    if set(config.get('source_sha256',{})) != {'native_campaign.py','native_campaign_watchdog.py'}:
        raise ValueError('Campaign source pin names differ')
    if any(queue.sha(directory/name)!=value for name,value in config['source_sha256'].items()):
        raise ValueError('Campaign supervisor/watchdog source changed; prepare a new version')
    if queue.sha(config['native_plan'])!=config['native_plan_sha256']:
        raise ValueError('Native baseline plan changed')
    plan=read_committed_json(config['native_plan'])
    if plan['code_sources']!=queue.sources() or plan['package_versions']!=queue.versions():
        raise ValueError('Native baseline implementation or packages drifted')
    probe=config['probe']; generic=config['generic']
    if (probe['model']!='large-v3' or probe['device']!='metal' or probe['beam_size']!=5
            or probe['task']!='transcribe' or probe['threads']!=4
            or not 0 < probe['outer_timeout_seconds'] <= 180
            or not 0 < probe['native_timeout_seconds'] <= 180 or not 0 < probe['rss_abort_bytes'] <= LIMIT):
        raise ValueError('Training probe exceeds the predeclared model/decode/resource bounds')
    if (generic['job_ids'] != [j['id'] for j in plan['jobs']]
            or generic['outer_timeout_seconds']!=3700 or generic['native_batch_timeout_seconds']!=3600
            or not 0 < generic['rss_abort_bytes'] <= LIMIT):
        raise ValueError('Generic serial jobs or resource bounds differ from the native queue')
    return config,plan


def latest(state,stage):
    return next((a for a in reversed(state['attempts']) if a['stage']==stage),None)


def metadata_only(value):
    forbidden={'predictions','reference_pt','reference_en','asr_hypotheses','asr_text','phones','raw_translation','translation','english','text'}
    if isinstance(value,dict):
        if forbidden & value.keys():raise ValueError('Refuse to commit private text/prediction payloads')
        for child in value.values():metadata_only(child)
    elif isinstance(value,list):
        for child in value:metadata_only(child)


def commit_files(paths,message):
    branch=subprocess.check_output(['git','branch','--show-current'],text=True).strip()
    if not branch.startswith('codex/'):
        raise ValueError('Campaign evidence commits require an isolated codex/ branch')
    for name in paths:
        path=Path(name)
        if path.suffix!='.json' or not path.resolve().is_relative_to((Path.cwd()/'results').resolve()):
            raise ValueError('Only owned metadata JSON under results/ can enter an automatic evidence commit')
        metadata_only(json.loads(path.read_text()))
    # Explicit paths preserve unrelated staged/user files. No push or history rewrite.
    subprocess.run(['git','add','--',*paths],check=True,capture_output=True,text=True)
    status=subprocess.run(['git','diff','--quiet','HEAD','--',*paths]).returncode
    if status:
        subprocess.run(['git','commit','--only','-m',message,'--',*paths],check=True,capture_output=True,text=True)
    return subprocess.check_output(['git','log','-1','--format=%H','--',paths[0]],text=True).strip()


def ensure_commit(attempt):
    for path,expected in attempt['files'].items():
        if queue.sha(path)!=expected:raise ValueError('Immutable attempt evidence changed before resume/commit')
    commit=commit_files(list(attempt['files']),f"research(native): record {attempt['stage']} {attempt['status']} attempt")
    for path in attempt['files']:
        data=subprocess.check_output(['git','show',f'{commit}:{Path(path).as_posix()}'])
        if __import__('hashlib').sha256(data).hexdigest()!=attempt['files'][path]:
            raise ValueError('Evidence commit does not contain every exact attempt file')
    attempt.update(commit=commit,committed=True)


def probe_result(native,declared):
    spec=declared['candidate']; runtime=native.get('runtime',{}); model=native.get('model',{})
    pins={'model_id':model.get('model_id'),'revision':model.get('revision'),'sha256':model.get('sha256'),
          'source_revision':runtime.get('source_revision')}
    build={k:runtime.get(k) for k in ('binary_sha256','library_sha256')}
    if (native.get('status')!='completed' or native.get('process_exit_code')!=0
            or native.get('metal_acceleration_claim') is not True or pins!=spec['pins'] or build!=declared['build']):
        raise ValueError('Large-v3 probe failed actual Metal/model/runtime identity validation')
    if native.get('decode',{}).get('beam_size')!=5:raise ValueError('Probe decode differs from beam5')


def asr_files():
    return {p.as_posix() for directory in ('results/asr','results/asr-queue') for p in Path(directory).glob('*.json')}


def execute_attempt(config,plan,state,state_path,stage):
    number=sum(a['stage']==stage for a in state['attempts'])+1
    private=state_path.parent/f'{stage}-attempt-{number:02d}-{uuid.uuid4().hex[:8]}'
    private.mkdir(parents=True,exist_ok=False)
    before=asr_files()
    attempt={'stage':stage,'number':number,'status':'running','private_output':str(private),
             'watchdog_checkpoint':str(private/'watchdog.json'),'committed':False,'before_asr_files':sorted(before)}
    state['attempts'].append(attempt);write_json(state_path,state)
    write_json(private/'attempt-start.json',attempt)
    event={'campaign_id':state['campaign_id'],'stage':stage,'attempt':number,'created_at':utcnow(),
           'code_commit':revision(),'campaign_config_sha256':state['config_sha256'],
           'private_output':str(private),'status':'failed','process':{'status':'not_started'}}
    try:
        env=dict(os.environ,PYTHONPATH=str(Path.cwd()/'src'),PYTHONNOUSERSITE='1')
        if stage=='probe':
            if queue.sha(config['probe_manifest'])!=config['probe_manifest_sha256']:raise ValueError('Training probe manifest changed')
            row=training_clip(config['probe_manifest'])
            if clip_identity(row)!=config['probe_clip'] or queue.sha(row['path'])!=row['audio_sha256']:
                raise ValueError('Training probe clip changed')
            queue.check_candidate(plan['candidates']['large-v3'])
            command=[sys.executable,'-m','ptdialect.cpp_runtime','transcribe',row['path'],'--output',str(private/'native'),
                     '--model','large-v3','--device','metal','--beam-size','5','--threads','4','--timeout-seconds',str(config['probe']['native_timeout_seconds'])]
            timeout=config['probe']['outer_timeout_seconds']; memory=config['probe']['rss_abort_bytes']
        else:
            command=[sys.executable,'-m','ptdialect.native_quality_queue','run',config['native_plan'],stage]
            timeout=config['generic']['outer_timeout_seconds'];memory=config['generic']['rss_abort_bytes']
        # Generic child takes this same native lock itself; the direct probe must also hold it.
        probe_lock=None
        try:
            if stage=='probe':
                probe_lock=Path('.artifacts/native-quality-queue.lock').open('a+')
                fcntl.flock(probe_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with (private/'stdout.log').open('w') as stdout,(private/'stderr.log').open('w') as stderr:
                process=watchdog.run(command,stdout,stderr,environment=env,timeout_seconds=timeout,
                                     rss_limit_bytes=memory,checkpoint=private/'watchdog.json')
        finally:
            if probe_lock is not None:probe_lock.close()
        event['process']=process
        if process['status']!='completed' or process['process_exit_code']!=0:
            raise ValueError('Bounded subprocess failed; no quality-ready completion inferred')
        if stage=='probe':
            native=json.loads((private/'native/report.json').read_text());probe_result(native,plan['candidates']['large-v3'])
            event.update(native={k:v for k,v in native.items() if k not in {'predictions','files'}},
                         quality_metrics='not_run; one training audio infrastructure probe')
        else:
            public_files=sorted(asr_files()-before)
            candidates=[p for p in public_files if p.startswith('results/asr-queue/') and json.loads(Path(p).read_text()).get('job_id')==stage]
            if len(candidates)!=1:raise ValueError('Expected one fresh scientific queue envelope')
            envelope=json.loads(Path(candidates[0]).read_text())
            if envelope.get('status')!='completed':raise ValueError('Scientific queue did not complete')
            event.update(asr_run_id=envelope['asr_run_id'],asr_evidence=envelope['asr_evidence'])
        event['status']='completed'
    except Exception as exc:
        event.update(error_type=type(exc).__name__,error=str(exc))
        if stage=='probe' and (private/'native/report.json').exists():
            native=json.loads((private/'native/report.json').read_text())
            event['native']={k:v for k,v in native.items() if k not in {'predictions','files'}}
    public_files=sorted(asr_files()-before)
    event_path=Path('results/native-campaign')/state['campaign_id']/f'{stage}-attempt-{number:02d}-{uuid.uuid4().hex[:8]}.json'
    write_json(event_path,event);public_files.append(event_path.as_posix())
    attempt.update(status=event['status'],event=event_path.as_posix(),files={p:queue.sha(p) for p in public_files})
    write_json(state_path,state)
    ensure_commit(attempt);write_json(state_path,state)
    return event


def run(config_file,campaign_id,*,max_stages=1,retry_failed=False):
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,60}',campaign_id):raise ValueError('Use a short lowercase campaign ID')
    if not 1 <= max_stages <= 9:raise ValueError('Bound serial work to 1–9 stages')
    if not subprocess.check_output(['git','branch','--show-current'],text=True).strip().startswith('codex/'):
        raise ValueError('Use an isolated codex/ branch before launching a campaign')
    config,plan=committed_config(config_file)
    state_path=Path('.artifacts/native-campaigns')/campaign_id/'state.json'
    state_path.parent.mkdir(parents=True,exist_ok=True)
    lock=Path('.artifacts/native-campaign.lock')
    with lock.open('a+') as controller:
        try:fcntl.flock(controller,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:raise ValueError('Another native campaign controller is active') from exc
        state=json.loads(state_path.read_text()) if state_path.exists() else {
            'campaign_id':campaign_id,'config_sha256':queue.sha(config_file),'attempts':[]}
        if state['config_sha256']!=queue.sha(config_file):raise ValueError('Resume requires the same immutable campaign config')
        for attempt in state['attempts']:
            if attempt['status']=='running':
                record_path=Path(attempt['watchdog_checkpoint'])
                if record_path.exists() and watchdog.live_recorded(json.loads(record_path.read_text())):
                    raise ValueError('An interrupted attempt still owns live descendants; do not launch another model')
                raise ValueError('Interrupted attempt requires explicit recovery before retry; preserve its private artifacts')
            if not attempt.get('committed'):ensure_commit(attempt);write_json(state_path,state)
            else:
                for path,expected in attempt['files'].items():
                    if queue.sha(path)!=expected:raise ValueError('Committed attempt evidence was changed')
        stages=['probe']+config['generic']['job_ids']
        count=0
        for stage in stages:
            committed_config(config_file)  # Recheck identity before each model, including long resumptions.
            previous=latest(state,stage)
            if previous and previous['status']=='completed':continue
            if previous and previous['status']=='failed' and not retry_failed:
                raise ValueError('Last attempt failed; use explicit retry after inspecting preserved failure')
            event=execute_attempt(config,plan,state,state_path,stage);count+=1
            print(json.dumps({'stage':stage,'status':event['status'],'commit':latest(state,stage).get('commit')}),flush=True)
            if event['status']!='completed' or count>=max_stages:break
        return state


def recover(config_file,campaign_id):
    """Metadata-only interrupted-attempt recovery; never infer a quality completion."""
    if not subprocess.check_output(['git','branch','--show-current'],text=True).strip().startswith('codex/'):
        raise ValueError('Use an isolated codex/ branch for campaign recovery')
    config,_=committed_config(config_file)
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,60}',campaign_id):raise ValueError('Invalid campaign ID')
    state_path=Path('.artifacts/native-campaigns')/campaign_id/'state.json'
    state=json.loads(state_path.read_text())
    if state['config_sha256']!=queue.sha(config_file):raise ValueError('Recovery requires the same immutable config')
    with Path('.artifacts/native-campaign.lock').open('a+') as controller:
        try:fcntl.flock(controller,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:raise ValueError('A live campaign controller still owns its allocation') from exc
        for attempt in state['attempts']:
            if attempt['status']!='running':continue
            checkpoint=Path(attempt['watchdog_checkpoint'])
            if checkpoint.exists() and watchdog.live_recorded(json.loads(checkpoint.read_text())):
                raise ValueError('Recorded owned descendants still live; recovery must not launch another model')
            event={'campaign_id':campaign_id,'stage':attempt['stage'],'attempt':attempt['number'],
                   'status':'failed','recovered_at':utcnow(),'code_commit':revision(),
                   'reason':'Supervisor interrupted; resource/commit completion cannot be certified. No model rerun or successful quality claim inferred.',
                   'private_output':attempt['private_output'],'quality_status':'unaccepted_interrupted_attempt'}
            event_path=Path('results/native-campaign')/campaign_id/f"{attempt['stage']}-recovered-{uuid.uuid4().hex[:8]}.json"
            write_json(event_path,event)
            files=sorted(asr_files()-set(attempt['before_asr_files']))+[event_path.as_posix()]
            attempt.update(status='failed',event=event_path.as_posix(),files={p:queue.sha(p) for p in files})
            write_json(state_path,state);ensure_commit(attempt);write_json(state_path,state)
        return state


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    prep=sub.add_parser('prepare');prep.add_argument('output');prep.add_argument('--native-plan',default='configs/native-asr-dev.v1.json')
    run_cli=sub.add_parser('run');run_cli.add_argument('config_file');run_cli.add_argument('campaign_id')
    run_cli.add_argument('--max-stages',type=int,default=1);run_cli.add_argument('--retry-failed',action='store_true')
    repair=sub.add_parser('recover');repair.add_argument('config_file');repair.add_argument('campaign_id')
    args=vars(parser.parse_args());command=args.pop('command')
    result=prepare(**args) if command=='prepare' else recover(**args) if command=='recover' else run(**args)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
