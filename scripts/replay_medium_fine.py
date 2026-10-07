"""Re-measure the quarantined default head using existing vectors and owned logs."""
from contextlib import ExitStack, nullcontext
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
from ptdialect.io import revision,utcnow,write_json

ROOT=Path('results/infrastructure/feature-provenance-incident-001')


def worker():
    import numpy as np
    from ptdialect import features,mlx_features,runner
    from ptdialect.ecapa_study import cohort_rows
    from ptdialect.stage_medium import MODEL_ID,PIN
    import ptdialect.feature_event_capture  # Refuse replay before ownership fix is integrated.
    original=json.loads((ROOT/'original-completed-result.json').read_text())
    calls={}
    def deny(name):
        def call(*args,**kwargs):
            calls[name]=calls.get(name,0)+1
            raise RuntimeError('Replay requires cached vectors: '+name)
        return call
    manifest,_,_,_,_=cohort_rows('fine')
    with ExitStack() as guards:
        guards.enter_context(patch.object(features,'_FrozenEncoder',side_effect=deny('encoder')))
        guards.enter_context(patch.object(features,'_audio',side_effect=deny('audio')))
        guards.enter_context(patch.object(mlx_features,'_execute',side_effect=deny('mlx_worker')))
        guards.enter_context(patch.object(features,'_model_lock',side_effect=lambda *a,**k:nullcontext()))
        features.MODEL_REVISIONS[MODEL_ID]=PIN
        measured,path=runner.experiment(manifest,'D11',whisper_model=MODEL_ID,allow_exploratory=True)
    report=dict(code_commit=revision(),recorded_at=utcnow(),replay_evidence=str(path),forbidden_calls=calls,
        replay_status=measured['status'],selection_or_quality_repair=False)
    if measured['status']!='completed':
        report['status']='replay_failed';write_json(ROOT/'replay.json',report);raise SystemExit(2)
    identities=measured['feature_identities']
    if len(identities)!=1 or identities[0]['model_id']!=MODEL_ID or identities[0]['revision']!=PIN:
        raise ValueError('Replay did not establish exactly one actual medium identity')
    a,b=original['predictions'],measured['predictions']
    if [(r['id_hash'],r['speaker_hash'],r['reference']) for r in a]!=[(r['id_hash'],r['speaker_hash'],r['reference']) for r in b]:
        raise ValueError('Replay evaluation identity/order differs')
    x=np.array([r['probabilities'] for r in a]);y=np.array([r['probabilities'] for r in b])
    maximum=float(np.abs(x-y).max())
    report.update(status='replayed' if maximum<=1e-5 else 'strict_probability_replay_mismatch',
        maximum_probability_difference=maximum,prespecified_absolute_tolerance=1e-5,
        argmax_mismatches=int(np.sum(x.argmax(1)!=y.argmax(1))),
        original_macro_f1=original['metrics']['speaker_balanced_macro_f1'],
        replay_macro_f1=measured['metrics']['speaker_balanced_macro_f1'],
        owned_feature_events=measured.get('feature_events'),old_artifact_mutated=False)
    write_json(ROOT/'replay.json',report)
    if report['status']!='replayed':raise SystemExit(2)


def main():
    if '--worker' in sys.argv:return worker()
    from ptdialect.ecapa_study import supervise
    from ptdialect.campaign import finish_interrupted
    if (ROOT/'replay.json').exists():raise FileExistsError('Preserve earlier replay evidence')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PTDIALECT_DEVICE='cpu',
        OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    before=set(Path('results/experiments/D11').glob('*.json'))
    guard=supervise([sys.executable,__file__,'--worker'],Path('.artifacts/logs/medium-fine-owned-replay.log'),120)
    owned=sorted(set(Path('results/experiments/D11').glob('*.json'))-before)
    if guard['guard_status']!='completed':finish_interrupted(owned,'failed','Owned medium replay watchdog failed')
    write_json(ROOT/'replay-guard.json',guard)
    if guard['guard_status']!='completed':raise SystemExit(2)


if __name__=='__main__':main()
