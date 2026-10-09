"""Exclusive serial label-budget DEV phase with nested-session cleanup."""
import json
import os
from pathlib import Path
import subprocess
import sys
from ptdialect.io import read_committed_json,revision,utcnow,write_json
from ptdialect.native_campaign_watchdog import run as supervise


def main():
    index=read_committed_json('results/checkpoints/label-budget-plans.json')
    evidence=Path('results/checkpoints/label-budget-campaign.json')
    state=json.loads(evidence.read_text()) if evidence.exists() else dict(started_at=utcnow(),code_commit=revision(),jobs=[])
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PTDIALECT_DEVICE='cpu',
        CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
        VECLIB_MAXIMUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
    for name in ('national','fine5','broad2'):
        plan=index['tasks'][name]['full_label_plan']
        if any(j['task']==name and j['status']=='completed' for j in state['jobs']):continue
        directory=Path('.artifacts/label-budget-campaign')/name;directory.mkdir(parents=True,exist_ok=True)
        attempt=len([j for j in state['jobs'] if j['task']==name])+1
        stem=directory/f'attempt-{attempt}'
        command=[sys.executable,'-m','ptdialect.full_label_study','run',plan,'--allow-encoder',
            '--allocated-model','--allocation-tag','root-exclusive-label-budget-20261201',
            '--job-seconds','900']
        with stem.with_suffix('.stdout.log').open('w') as out,stem.with_suffix('.stderr.log').open('w') as err:
            guard=supervise(command,out,err,environment=env,timeout_seconds=1200,rss_limit_bytes=10*1024**3,
                checkpoint=stem.with_suffix('.watchdog.json'))
        run_path=Path(plan).parent/'development-runs.json'
        checkpoint=read_committed_json(run_path) if run_path.exists() else {'jobs':[]}
        completed={j['job_key'] for j in checkpoint['jobs'] if j['status']=='completed'}
        expected={f"{r['recipe_id']}/{budget}" for r in read_committed_json(plan)['recipes'] for budget in (.8,1.)}
        passed=guard['status']=='completed' and guard['process_exit_code']==0 and completed==expected
        state['jobs'].append(dict(task=name,attempt=attempt,status='completed' if passed else 'failed',plan=plan,
            process_guard=guard,completed_job_keys=sorted(completed),expected_job_keys=sorted(expected),
            scope='Development only; all three tasks must finish before adaptive deployment freeze/test'))
        state.update(status='running' if passed else 'failed',updated_at=utcnow());write_json(evidence,state)
        subprocess.run(['git','add',str(evidence)],check=True)
        subprocess.run(['git','commit','-m',f'Record guarded {name} full-label development campaign'],check=True)
        print(name,state['jobs'][-1]['status'],flush=True)
        if not passed:raise SystemExit(2)
    state.update(status='completed',finished_at=utcnow());write_json(evidence,state)
    subprocess.run(['git','add',str(evidence)],check=True)
    subprocess.run(['git','commit','-m','Close all three guarded label-budget development tasks'],check=True)


if __name__=='__main__':main()
