"""Bound the prespecified TRAIN-only extension and freeze its DEV data choice."""
import os
from pathlib import Path
import sys
from ptdialect.io import read_committed_json,revision,utcnow,write_json
from ptdialect.native_campaign_watchdog import run as supervise

PLAN='results/augmentation/9406cfd17fffa63f/plan.json'


def main():
    evidence=Path(PLAN).parent/'outer-guard.json'
    if evidence.exists():raise FileExistsError('Preserve prior augmented-development attempt')
    private=Path('.artifacts/augmentation-campaign');private.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PTDIALECT_DEVICE='cpu',CUDA_VISIBLE_DEVICES='',
        OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    command=[sys.executable,'-m','ptdialect.augmentation_study','run',PLAN,'--allow-encoder','--allocated-model',
        '--allocation-tag','root-exclusive-train-only-extension','--job-seconds','600']
    with (private/'stdout.log').open('w') as out,(private/'stderr.log').open('w') as err:
        guard=supervise(command,out,err,environment=env,timeout_seconds=900,rss_limit_bytes=10*1024**3,
            checkpoint=private/'watchdog.json')
    state=read_committed_json(Path(PLAN).parent/'development-runs.json')
    complete={j['recipe_id'] for j in state['jobs'] if j['status']=='completed'}
    expected={r['recipe_id'] for r in read_committed_json(PLAN)['recipes']}
    passed=guard['status']=='completed' and guard['process_exit_code']==0 and complete==expected
    write_json(evidence,dict(status='completed' if passed else 'failed',recorded_at=utcnow(),code_commit=revision(),
        process_guard=guard,completed_recipes=sorted(complete),expected_recipes=sorted(expected),test_quality_scored=False))
    import subprocess
    subprocess.run(['git','add',str(evidence)],check=True)
    subprocess.run(['git','commit','-m','Record guarded TRAIN-only extension development phase'],check=True)
    if not passed:raise SystemExit(2)
    from ptdialect.augmentation_study import freeze
    choice=freeze(PLAN)
    print('Selected final regional data choice:',choice['selected'],flush=True)


if __name__=='__main__':main()
