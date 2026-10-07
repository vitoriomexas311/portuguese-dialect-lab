"""Serial, explicitly allocated CPU development screening after a passed resource pilot."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
from .io import revision, utcnow, write_json
from .stage_medium import MODEL_ID, PIN


def worker(mode):
    import torch
    from . import features
    from .ecapa_study import cohort_rows
    from .runner import experiment
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    manifest, _, _, _, _ = cohort_rows(mode)
    features.MODEL_REVISIONS[MODEL_ID] = PIN
    result, path = experiment(manifest, 'D11', whisper_model=MODEL_ID,
        allow_exploratory=mode == 'fine', seed=42, train_limit=150,
        eval_limit=50, split='dev', duration=10, labeled_fraction=.8)
    print(json.dumps({'path': str(path), 'status': result['status']}), flush=True)
    if result['status'] != 'completed':
        raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', choices=('fine', 'national'))
    parser.add_argument('--allocation-tag')
    args = parser.parse_args()
    if args.worker:
        if not args.allocation_tag:
            parser.error('Explicit coordinator allocation required')
        return worker(args.worker)
    if not args.allocation_tag:
        parser.error('Explicit coordinator allocation required')
    pilot = json.loads(Path('results/infrastructure/whisper-medium-probe.json').read_text())
    if pilot['status'] != 'probe_passed' or pilot['revision'] != PIN:
        raise ValueError('A passed immutable medium resource pilot is required')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PTDIALECT_DEVICE='cpu',
        CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
    from .ecapa_study import supervise
    destination = Path('results/infrastructure/whisper-medium-screening.json')
    if destination.exists():
        raise FileExistsError('Preserve prior screening evidence')
    report = {'status': 'running', 'started_at': utcnow(), 'code_commit': revision(),
        'allocation_tag': args.allocation_tag, 'model_id': MODEL_ID, 'revision': PIN,
        'scope': 'Two matched development cohorts; no test audio or labels',
        'jobs': [], 'torch_threads': 4, 'blas_threads': 1}
    write_json(destination, report)
    for mode in ('fine', 'national'):
        before = set(Path('results/experiments/D11').glob('*.json'))
        guard = supervise([sys.executable, '-m', 'ptdialect.medium_screening', '--worker', mode,
            '--allocation-tag', args.allocation_tag],
            Path('.artifacts/logs') / f'whisper-medium-{mode}.log', 3600)
        owned = sorted(set(Path('results/experiments/D11').glob('*.json')) - before)
        for path in owned:
            item = json.loads(path.read_text())
            if item.get('status') == 'running':
                item.update(status=guard['guard_status'], finished_at=utcnow(), external_guard=guard)
                write_json(path, item)
        report['jobs'].append({'mode': mode, 'guard': guard, 'artifacts': [str(p) for p in owned]})
        write_json(destination, report)
        if guard['exit_code'] != 0 or guard['guard_status'] != 'completed':
            report.update(status='failed', finished_at=utcnow())
            write_json(destination, report)
            raise SystemExit(2)
    report.update(status='completed', finished_at=utcnow())
    write_json(destination, report)


if __name__ == '__main__':
    main()
