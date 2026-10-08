"""Allocated cache-only D27 label-reveal study with immutable source pins."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from .io import digest, read_committed_json, read_jsonl, revision, utcnow, write_json

PIN_SOURCE = 'results/experiments/D38/D38-dev-s42-20261201T202055302422+0000.json'
PINS = {'facebook/wav2vec2-xls-r-300m': '1a640f32ac3e39899438a2931f9924c02f080a54',
        'microsoft/wavlm-base-plus': '4c66d4806a428f2e922ccfa1a962776e232d487b',
        'openai/whisper-small': '973afd24965f72e36ca33b3055d56a652f456b4d'}
FEATURE_SHA = '15b0d3e909af135d144960b0c6c468312785bd758d28846baae04fae2d1ec9ae'
SEEDS = (17, 42, 73)


def environment():
    expected = {name: '1' for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')}
    expected.update(PTDIALECT_DEVICE='cpu', CUDA_VISIBLE_DEVICES='')
    if any(os.environ.get(name) != value for name, value in expected.items()):
        raise ValueError('Explicit one-thread CPU and offline environment required: ' + str(expected))
    return expected


def pinned_evidence():
    source = read_committed_json(PIN_SOURCE)
    identities = [identity for identity in source['feature_identities'] if identity.get('feature') in ('xlsr', 'wavlm', 'whisper')]
    if ({i['model_id']: i['revision'] for i in identities} != PINS or
            len(identities) != 3 or any(i['implementation_sha256'] != FEATURE_SHA for i in identities)):
        raise ValueError('Committed D38 source does not prove the declared three immutable encoder pins')
    return {'path': PIN_SOURCE, 'public_json_sha256': hashlib.sha256(Path(PIN_SOURCE).read_bytes()).hexdigest(),
            'feature_identities': identities, 'pins': PINS}


@contextmanager
def pinned_cached_condition():
    from huggingface_hub import HfApi
    from . import features
    old_pins, old_seconds = dict(features.MODEL_REVISIONS), features.MAX_SECONDS
    try:
        features.MODEL_REVISIONS.clear(); features.MODEL_REVISIONS.update(PINS)
        features.MAX_SECONDS = 10
        with patch.object(HfApi, 'model_info', side_effect=AssertionError('Latest-revision resolution is forbidden; immutable AL pins required')):
            yield
    finally:
        features.MODEL_REVISIONS.clear(); features.MODEL_REVISIONS.update(old_pins)
        features.MAX_SECONDS = old_seconds


def cohort(mode):
    from .benchmark import balanced_subset, benchmark_identity, summary, validate_isolation
    if mode not in ('national', 'fine'):
        raise ValueError('Only frozen national/fine development cohorts are allocated')
    manifest = '.artifacts/data/benchmark-regional.jsonl' if mode == 'fine' else '.artifacts/data/benchmark.jsonl'
    records = read_jsonl(manifest); validate_isolation(records)
    eligible = summary(records)
    if mode == 'fine':
        labels = sorted(label for label, value in eligible.items() if
                        value['splits']['train']['speakers'] >= 2 and value['splits']['dev']['speakers'] >= 2)
    else:
        labels = sorted(label for label, value in eligible.items() if value['primary_eligible'])
    train = balanced_subset([r for r in records if r['split'] == 'train' and r['label'] in labels], 150, seed=42)
    dev = balanced_subset([r for r in records if r['split'] == 'dev' and r['label'] in labels], 50, seed=42)
    identity = benchmark_identity(records)
    return dict(manifest=manifest, labels=labels, benchmark_identity=identity,
        output_root=str(Path('results/active') / f'{identity[:12]}-multi_encoder-D27'),
        training_candidate_digest=digest([r['id'] for r in train]), evaluation_digest=digest([r['id'] for r in dev]),
        candidate_clips=len(train), candidate_speakers=len({r['speaker_id'] for r in train}),
        evaluation_clips=len(dev), evaluation_speakers=len({r['speaker_id'] for r in dev}),
        pool_seconds=sum(min(float(r['duration']), 10) for r in train))


def validate_results(paths, expected):
    from .active import STRATEGIES
    rows = [json.loads(path.read_text()) for path in paths]
    if len(rows) != 18 or {(row.get('strategy'), row.get('seed')) for row in rows} != {(s, seed) for s in STRATEGIES for seed in SEEDS}:
        raise ValueError('Expected exactly six strategies by three seeds')
    legacy_root = Path('results/active') / f"{expected['benchmark_identity'][:12]}-whisper"
    legacy = {(row['strategy'], row['seed']): row for path in legacy_root.glob('*.json')
              if (row := json.loads(path.read_text())).get('status') == 'completed' and 'strategy' in row}
    for row in rows:
        audit = row.get('feature_audit', {})
        if (row.get('status') != 'completed' or row.get('detector_method') != 'D27' or len(row.get('rounds', [])) != 5
                or row.get('benchmark_identity') != expected['benchmark_identity'] or row['labels'] != expected['labels']
                or row.get('evaluation_digest') != expected['evaluation_digest']
                or row.get('training_candidate_digest') != expected['training_candidate_digest']
                or abs(row['pool_seconds'] - expected['pool_seconds']) > 1e-6):
            raise ValueError('D27 AL completed-run cohort/digests differ from the declared recipe')
        if audit.get('forbidden_calls') != {} or audit.get('read_only_lock_bypasses') != 3:
            raise ValueError('Strict cache-only extraction denial or scoped lock audit failed')
        events = audit.get('feature_events', [])
        if len(events) != 3 or any(event['computed'] != 0 or event['cache_hits'] != expected['candidate_clips'] + expected['evaluation_clips'] for event in events):
            raise ValueError('Every encoder feature row must be a cache hit')
        if ({i['model_id']: i['revision'] for i in audit.get('feature_identities', [])} != PINS or
                any(i['implementation_sha256'] != FEATURE_SHA for i in audit['feature_identities'])):
            raise ValueError('Observed AL feature pin/source differs from committed screening evidence')
        baseline = legacy.get((row['strategy'], row['seed']))
        if baseline is None or any(baseline[key] != row[key] for key in ('initial_seed_digest', 'evaluation_digest', 'labels', 'pool_seconds')):
            raise ValueError('Legacy and D27 seed/evaluation/budget cohorts do not match')
    return rows


def worker(mode, evidence):
    from .active import simulate
    checks = dict(environment=environment(), pin_source=pinned_evidence(), cohort=cohort(mode))
    root = Path(checks['cohort']['output_root']); before = set(root.glob('*.json'))
    report = dict(status='running', code_commit=revision(), checks=checks, test_audio_accessed=False)
    write_json(evidence, report)
    try:
        with pinned_cached_condition():
            simulate(checks['cohort']['manifest'], feature='multi_encoder', detector_method='D27',
                train_limit=150, eval_limit=50, seeds=SEEDS, allow_exploratory=mode == 'fine')
        paths = sorted(set(root.glob('*.json')) - before)
        rows = validate_results(paths, checks['cohort'])
        report.update(status='completed', result_paths=[str(p) for p in paths],
            result_json_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            result_count=len(rows), source_and_cohort_validation='passed')
    except Exception as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        report['finished_at'] = utcnow(); write_json(evidence, report)


def run(mode, evidence):
    from .ecapa_study import supervise
    evidence = Path(evidence)
    if evidence.exists():
        raise FileExistsError('Preserve earlier AL attempts; choose a new evidence path')
    checks = dict(environment=environment(), pin_source=pinned_evidence(), cohort=cohort(mode))
    root = Path(checks['cohort']['output_root']); before = set(root.glob('*.json'))
    report = dict(status='running', mode=mode, started_at=utcnow(), code_commit=revision(), checks=checks,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), test_audio_accessed=False,
        scope='Explicit coordinator cheap-head allocation; existing cached features only, no new model computation')
    write_json(evidence, report)
    child = evidence.with_suffix('.worker.json')
    command = [sys.executable, '-m', 'ptdialect.active_d27_study', '--mode', mode, '--evidence', str(child), '--worker']
    log = Path('.artifacts/guards') / (evidence.stem + '.log'); log.parent.mkdir(parents=True, exist_ok=True)
    guard = supervise(command, log, timeout=600, memory_limit=10 * 1024**3)
    proof = json.loads(child.read_text()) if child.exists() else {}
    paths = sorted(set(root.glob('*.json')) - before)
    finalized = []
    for path in paths:
        row = json.loads(path.read_text())
        if row.get('status') == 'running':
            preserved = evidence.parent / (path.stem + '.before-finalization.json')
            preserved.write_bytes(path.read_bytes())
            row.update(status='timed_out' if guard['guard_status'] == 'timed_out' else 'failed_terminated',
                error='External cohort worker ended before this owned run completed',
                interrupted_running_record=dict(path=str(preserved), sha256=hashlib.sha256(preserved.read_bytes()).hexdigest()))
            write_json(path, row); finalized.append(str(path))
    passed = guard['exit_code'] == 0 and proof.get('status') == 'completed'
    report.update(status='completed' if passed else 'failed_guarded_attempt', guard=guard, worker=proof,
        finalized_incomplete_results=finalized, finished_at=utcnow(), result_paths=[str(p) for p in paths])
    write_json(evidence, report)
    print(json.dumps(report, indent=2))
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('national', 'fine'), required=True)
    parser.add_argument('--evidence', required=True)
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    if args.worker:
        worker(args.mode, args.evidence)
    elif not run(args.mode, args.evidence):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
