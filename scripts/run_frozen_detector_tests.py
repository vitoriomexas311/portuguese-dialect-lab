"""Execute every committed detector recipe, ten-second phase before three-second."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from ptdialect.campaign import DEADLINE
from ptdialect.io import read_committed_json,revision,utcnow,write_json
from ptdialect.native_campaign_watchdog import run as supervise


def cases():
    index=read_committed_json('results/checkpoints/label-budget-plans.json');result=[]
    for name in ('national','fine5','broad2'):
        item=index['tasks'][name]
        result.append(dict(name=name+'-primary',manifest=item['manifest'],selection=item['selection']))
        choice=read_committed_json(Path(item['full_label_plan']).parent/'deployment-choice.json')
        for path in choice['both_budget_test_freezes']:
            result.append(dict(name=name+'-'+Path(path).stem,manifest=item['manifest'],selection=path))
    choice=read_committed_json('results/augmentation/9406cfd17fffa63f/final-deployment-choice.json')
    result.append(dict(name='fine5-final-data-choice',manifest=choice['selected_manifest'],selection=choice['test_selection']))
    return result


def main():
    evidence=Path('results/checkpoints/frozen-detector-campaign.json')
    state=json.loads(evidence.read_text()) if evidence.exists() else dict(started_at=utcnow(),code_commit=revision(),jobs=[])
    jobs=cases();stop=datetime.fromisoformat(DEADLINE).timestamp()-90*60
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PTDIALECT_DEVICE='cpu',CUDA_VISIBLE_DEVICES='',
        OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    for duration in (10,3,30):
        for case in jobs:
            selection=read_committed_json(case['selection'])
            if duration not in selection['test_recipe']['duration_seconds']:continue
            key=case['name']+'/'+str(duration)
            if any(j['key']==key and j['status']=='completed' and
                   (not j.get('unavailable') or duration>10) for j in state['jobs']):continue
            if time.time()>=stop:
                state.update(status='stopped_reporting_reserve',updated_at=utcnow());write_json(evidence,state);return
            private=Path('.artifacts/frozen-detector-campaign')/case['name']/str(duration)
            private.mkdir(parents=True,exist_ok=True)
            command=[sys.executable,'-m','ptdialect.finalist_campaign',case['manifest'],case['selection'],
                '--durations',str(duration),'--job-seconds','1800']
            with (private/'stdout.log').open('w') as out,(private/'stderr.log').open('w') as err:
                guard=supervise(command,out,err,environment=env,timeout_seconds=min(2700,max(1,stop-time.time())),
                    rss_limit_bytes=10*1024**3,checkpoint=private/'watchdog.json')
            checksum=hashlib.sha256(Path(case['selection']).read_bytes()).hexdigest()
            child=Path('results/checkpoints')/f"finalists-{Path(case['selection']).stem}-{checksum[:12]}.json"
            summary=read_committed_json(child) if child.exists() else {'jobs':[],'unavailable_conditions':[]}
            expected={(method,seed,duration) for method in selection['finalists'] for seed in selection['test_recipe']['seeds']}
            complete={(j['method_id'],j['seed'],j['duration']) for j in summary['jobs'] if j['status'] in {'finished','reused_completed'}}
            unavailable=any(j['requested_seconds']==duration for j in summary['unavailable_conditions'])
            passed=guard['status']=='completed' and guard['process_exit_code']==0 and (expected<=complete or unavailable)
            state['jobs'].append(dict(key=key,case=case,duration=duration,status='completed' if passed else 'failed',
                guard=guard,checkpoint=str(child),unavailable=unavailable,selection_sha256=checksum))
            state.update(status='running' if passed else 'failed',updated_at=utcnow());write_json(evidence,state)
            subprocess.run(['git','add',str(evidence)],check=True)
            subprocess.run(['git','commit','-m',f'Record frozen {case["name"]} {duration}s evaluation phase'],check=True)
            print(key,state['jobs'][-1]['status'],flush=True)
            if not passed:raise SystemExit(2)
    state.update(status='completed',finished_at=utcnow());write_json(evidence,state)
    subprocess.run(['git','add',str(evidence)],check=True)
    subprocess.run(['git','commit','-m','Close all frozen detector recipes without test-based reselection'],check=True)


if __name__=='__main__':main()
