"""Allocated fixed D36 national screening; all speech-model/audio paths must remain unused."""
import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from ptdialect import features,mlx_features
from ptdialect.ecapa_study import supervise
from ptdialect.io import revision,utcnow,write_json
from ptdialect.runner import experiment


def worker(evidence):
    calls=Counter()
    bypasses=[]
    def blocked(name):
        def fail(*args,**kwargs):
            calls[name]+=1
            raise RuntimeError('Allocated D36 cache-only guard forbids '+name)
        return fail
    def cached_read_lock(*args,**kwargs):
        # Allowed only while all extraction endpoints below are denied.
        bypasses.append(1)
        return nullcontext()
    with patch.object(features,'_FrozenEncoder',side_effect=blocked('_FrozenEncoder')), \
         patch.object(features,'_audio',side_effect=blocked('_audio')), \
         patch.object(mlx_features,'_execute',side_effect=blocked('mlx_execute')), \
         patch.object(features,'_model_lock',side_effect=cached_read_lock):
        result,path=experiment('.artifacts/data/benchmark.jsonl','D36',seed=42,train_limit=150,eval_limit=50,
            labeled_fraction=.8,duration=10,split='dev',fit_seconds=60)
    report=dict(result_path=str(path),result_status=result['status'],forbidden_calls=dict(calls),
        scoped_read_only_lock_bypasses=len(bypasses),
        strict_cache_only=True,models_and_audio_loading_forbidden=True,source_code_commit=revision())
    write_json(evidence,report)
    return result['status']=='completed' and not calls


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--evidence',required=True)
    parser.add_argument('--worker',action='store_true');args=parser.parse_args()
    path=Path(args.evidence).resolve()
    if args.worker:
        if not worker(path):raise SystemExit(2)
        return
    if path.exists():raise FileExistsError('Preserve prior cache-only attempts; choose a new evidence path')
    script=Path(__file__).resolve();worktree=script.parents[1]
    command=[sys.executable,str(script),'--worker','--evidence',str(path.with_suffix('.worker.json'))]
    log=Path('.artifacts/guards')/(path.stem+'.log');log.parent.mkdir(parents=True,exist_ok=True)
    report=dict(started_at=utcnow(),method_id='D36',model_code_commit=revision(),
        guard_source_commit=subprocess.check_output(['git','-C',str(worktree),'rev-parse','HEAD'],text=True).strip(),
        guard_source_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),command=command,
        fixed_recipe=dict(seed=42,labeled_fraction=.8,train_limit=150,eval_limit=50,duration=10,split='dev'),
        scope='Explicit coordinator cache-only allocation; three independently weighted linear heads; no ratio/parameter search')
    write_json(path,dict(report,status='running'))
    guard=supervise(command,log,120,memory_limit=10*1024**3)
    child=path.with_suffix('.worker.json')
    proof=json.loads(child.read_text()) if child.exists() else {}
    passed=guard['exit_code']==0 and proof.get('result_status')=='completed' and proof.get('forbidden_calls')=={}
    report.update(status='completed' if passed else 'failed_cache_only_attempt',guard=guard,cache_only_proof=proof,finished_at=utcnow())
    write_json(path,report)
    print(json.dumps(report,indent=2))
    if not passed:raise SystemExit(2)


if __name__=='__main__':main()
