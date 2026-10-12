"""Predeclared matched-budget external contrast of original national finalists.

Planning uses canonical metadata, never canonical quality. Execution reuses
frozen npz vectors only, after the separate chosen deployment challenge ends.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from .io import digest, read_committed_json, revision, utcnow, write_json

METHODS = ('D38', 'D34', 'D11')
LABELS = ['pt-BR', 'pt-PT']
COMPONENTS = {'D38': ('xlsr', 'wavlm', 'whisper', 'qwen_encoder'),
              'D34': ('xlsr', 'wavlm', 'whisper'), 'D11': ('whisper',)}
WIDTHS = {'xlsr': 2048, 'wavlm': 1536, 'whisper': 1536, 'qwen_encoder': 2048}
FEATURES = {'D38': 'multi_encoder_qwen', 'D34': 'multi_encoder', 'D11': 'whisper'}
ARTIFACT_FIELDS = ('training_digest', 'labels', 'feature', 'feature_identities', 'feature_routing', 'code_commit',
    'temperature', 'abstention_threshold', 'estimator_parameters', 'feature_model_overrides',
    'feature_override_helper_sha256', 'calibration_identity')
MATCH_FIELDS = ('training_digest', 'evaluation_digest', 'labels', 'calibration_identity', 'benchmark_identity',
                'manifest_digest', 'training_clips', 'training_speakers', 'evaluation_clips')
PROTOCOL = 'docs/methods/external-primary-comparison.md'
SOURCES = ('external_primary_comparison.py', 'external_challenge.py', 'inference.py', 'metrics.py',
    'calibration.py', 'features.py', 'feature_dispatch.py', 'extended_features.py', 'mlx_features.py',
    'mlx_runtime.py', 'model_variants.py', 'estimators.py', 'balanced_estimators.py', 'four_encoder.py', 'io.py')


class ContrastUnavailable(ValueError):
    pass


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bind(path): return dict(path=str(path), sha256=sha(path))


def committed(item):
    value = read_committed_json(item['path'])
    if sha(item['path']) != item['sha256']:
        raise ContrastUnavailable('Committed source changed')
    return value


def sources(): return {name: sha(Path(__file__).with_name(name)) for name in SOURCES}


def versions():
    return {name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'scikit-learn', 'joblib')}


def canonical_metadata(row, selection):
    """Whitelist scientific identity only; never access quality or predictions."""
    method = row.get('method_id')
    if (method not in METHODS or row.get('status') != 'completed' or row.get('evaluation_split') != 'test' or
            row.get('seed') != 42 or row.get('condition_seconds') != 10 or row.get('labeled_fraction') != .8 or
            row.get('selection_freeze') != selection or row.get('labels') != LABELS or
            row.get('benchmark_identity') != selection.get('benchmark_identity') or
            row.get('manifest_digest') != selection.get('manifest_digest')):
        raise ContrastUnavailable('Not an exact original primary.8 national seed42/10s canonical artifact')
    if row.get('feature') != FEATURES[method]:
        raise ContrastUnavailable('Original primary detector representation differs')
    pins = {i['model_id']: i['revision'] for i in row.get('feature_identities', []) if 'model_id' in i}
    if (pins != selection.get('selected_feature_revisions', {}).get(method, {}) or
            row.get('estimator_parameters', {}) != selection.get('selected_estimator_parameters', {}).get(method, {}) or
            row.get('feature_model_overrides', {}) != selection.get('selected_feature_model_overrides', {}).get(method, {})):
        raise ContrastUnavailable('Canonical checkpoint or classifier differs from original frozen recipe')
    helper = selection.get('selected_feature_override_helper_sha256', {}).get(method)
    if helper and helper != row.get('feature_override_helper_sha256'):
        raise ContrastUnavailable('Canonical override helper differs from original freeze')
    if method == 'D38' and row.get('feature_routing') != selection.get('selected_feature_routing', {}).get(method):
        raise ContrastUnavailable('Four-encoder routing differs from original freeze')
    identities = row.get('feature_identities', [])
    if [i.get('feature') for i in identities] != list(COMPONENTS[method]):
        raise ContrastUnavailable('Declared primary finalist feature components differ')
    calibration = row.get('calibration_identity')
    if (not isinstance(calibration, dict) or calibration.get('split') != 'dev' or
            not all(calibration.get(key) for key in ('ordered_id_digest', 'ordered_speaker_digest', 'speaker_set_digest')) or
            not all(isinstance(calibration.get(key), int) and not isinstance(calibration[key], bool) and calibration[key] > 0
                    for key in ('clips', 'speakers')) or
            calibration.get('benchmark_identity') != selection['benchmark_identity']):
        raise ContrastUnavailable('Exact canonical calibration-DEV identity required')
    if (not isinstance(row.get('model_artifact_sha256'), str) or len(row['model_artifact_sha256']) != 64 or
            any(c not in '0123456789abcdef' for c in row['model_artifact_sha256'])):
        raise ContrastUnavailable('Canonical artifact serialization SHA missing')
    expected = {key: row.get(key) for key in ARTIFACT_FIELDS}
    if (not isinstance(expected['temperature'], dict) or not isinstance(expected['abstention_threshold'], dict) or
            not isinstance(expected['temperature'].get('T'), (int, float)) or not math.isfinite(expected['temperature']['T']) or
            isinstance(expected['temperature']['T'], bool) or expected['temperature']['T'] <= 0):
        raise ContrastUnavailable('Stored canonical temperature and threshold required')
    cutoff = expected['abstention_threshold'].get('threshold')
    if isinstance(cutoff, bool) or not isinstance(cutoff, (int, float)) or not math.isfinite(cutoff) or not 0 <= cutoff <= 1.01:
        raise ContrastUnavailable('Exact finite stored canonical threshold required')
    return dict(method_id=method, artifact=dict(path=row['model_artifact'], sha256=row['model_artifact_sha256']),
        expected=expected, duration=10, feature_width=sum(WIDTHS[n] for n in COMPONENTS[method]),
        feature_revisions=pins, matched_population={key: row.get(key) for key in MATCH_FIELDS})


def matched_candidates(candidates):
    if set(candidates) != set(METHODS):
        raise ContrastUnavailable('All three original national finalists must be bound')
    first = candidates[METHODS[0]]['matched_population']
    if any(not first.get(key) for key in MATCH_FIELDS) or any(candidates[m]['matched_population'] != first for m in METHODS):
        raise ContrastUnavailable('Training/calibration-DEV/canonical-test population identities differ')
    identities = {}
    for method in METHODS:
        for identity in candidates[method]['expected']['feature_identities']:
            name = identity['feature']
            if name in identities and identity != identities[name]:
                raise ContrastUnavailable('Shared frontend identities differ across primary artifacts')
            if identity.get('sample_rate') != 16000 or identity.get('max_seconds') != 10:
                raise ContrastUnavailable('Only exact stored10s/16k frontend caches are supported')
            identities[name] = identity
    return identities


def create_plan(selection_file, external_freeze, output, *, canonical_paths=None):
    destination = Path(output)
    if destination.exists(): raise FileExistsError('Preserve the earlier contrast plan')
    if (Path(external_freeze).parent / 'result.json').exists():
        raise ContrastUnavailable('Contrast must be predeclared before the external result exists')
    selection = read_committed_json(selection_file); external = read_committed_json(external_freeze)
    if (selection.get('finalists') != list(METHODS) or selection.get('test_recipe', {}).get('labeled_fraction') != .8 or
            selection.get('benchmark_track') != 'primary'):
        raise ContrastUnavailable('Unchanged original national-primary three-finalist.8 freeze required')
    header = external.get('header_audit', {})
    if (external.get('schema') != 'chosen-national-voxforge-freeze-v1' or header.get('clips') != 830 or
            header.get('accounts') != 92 or header.get('by_label') != {'pt-BR': {'clips': 814, 'accounts': 90}, 'pt-PT': {'clips': 16, 'accounts': 2}} or
            external.get('quality_scored') is not False):
        raise ContrastUnavailable('Original complete unscored830/92 external freeze required')
    paths = canonical_paths if canonical_paths is not None else [p for method in METHODS
             for p in sorted((Path('results/experiments') / method).glob(f'{method}-test-*.json'))]
    candidates = {}; copies = defaultdict(list)
    for path in paths:
        row = read_committed_json(path)
        # Ignore other immutable test recipes by metadata only, never their scores.
        if not (row.get('status') == 'completed' and row.get('selection_freeze') == selection and
                row.get('seed') == 42 and row.get('condition_seconds') == 10): continue
        candidate = canonical_metadata(row, selection); method = candidate['method_id']
        if method in candidates and candidate != candidates[method]:
            raise ContrastUnavailable('Ambiguous repeated canonical metadata/artifact; no quality-based choice allowed')
        candidates[method] = candidate; copies[method].append(bind(path))
    identities = matched_candidates(candidates)
    main_ids = {i['feature']: i for i in external['artifact_expected']['feature_identities']}
    if identities != main_ids:
        raise ContrastUnavailable('Primary frontend cache identities differ from chosen deployment warm-cache source')
    for candidate in candidates.values():
        if sha(candidate['artifact']['path']) != candidate['artifact']['sha256']:
            raise ContrastUnavailable('Primary canonical artifact bytes changed')
    if sha(external['private_cohort']) != external['private_cohort_sha256']:
        raise ContrastUnavailable('Frozen private whole-cohort index changed')
    main_selection = committed(dict(path=external['test_selection'], sha256=external['test_selection_sha256']))
    if main_selection.get('finalists') != ['D38'] or main_selection['test_recipe'].get('labeled_fraction') != 1.:
        raise ContrastUnavailable('Chosen deployment context differs from the separate D38 budget1 track')
    result = dict(schema='external-primary-contrast-plan-v1', created_at=utcnow(), code_commit=revision(),
        source_sha256=sources(), protocol_sha256=sha(PROTOCOL), core_versions=versions(),
        requirements_lock_sha256=sha('requirements.lock.txt'),
        primary_selection=bind(selection_file), external_freeze=bind(external_freeze), methods=list(METHODS),
        candidates={method: dict(candidates[method], canonical_sources=copies[method]) for method in METHODS},
        component_identities=identities, cohort=dict(clips=830, accounts=92, labels=LABELS,
            by_label=header['by_label'], identity=external['challenge_identity'], ordered_id_digest=external['ordered_challenge_id_digest']),
        private_cohort=dict(path=external['private_cohort'], sha256=external['private_cohort_sha256']),
        main_deployment_context=dict(artifact_sha256=external['artifact_sha256'],
            labeled_fraction=main_selection['test_recipe']['labeled_fraction'], separately_reported=True,
            fair_matched_budget_method_comparison=False),
        prediction_rule='Exact stored head + stored temperature + stored threshold; all830 rows; no fit/selection/subset',
        bootstrap=dict(resamples=1000, seed=42, unit='source account', stratified_by_reference_label=True),
        whole_three_required=True, quality_accessed_for_planning=False, model_loaded=False, new_method_count=0,
        main_result_gate='Committed chosen-deployment whole830 result must complete before any cached comparison')
    write_json(destination, result); return result


def load_plan(path):
    value = read_committed_json(path)
    if (value.get('schema') != 'external-primary-contrast-plan-v1' or value.get('source_sha256') != sources() or
            value.get('protocol_sha256') != sha(PROTOCOL) or value.get('core_versions') != versions()):
        raise ContrastUnavailable('Contrast plan source/protocol/core runtime changed')
    if value.get('requirements_lock_sha256') != sha('requirements.lock.txt'):
        raise ContrastUnavailable('Contrast core lock changed')
    selection = committed(value['primary_selection']); external = committed(value['external_freeze'])
    candidates = {}
    for method in METHODS:
        expected = value['candidates'][method]
        for source in expected['canonical_sources']:
            actual = canonical_metadata(committed(source), selection)
            if any(actual[key] != expected[key] for key in actual):
                raise ContrastUnavailable('Primary canonical metadata changed')
        if sha(expected['artifact']['path']) != expected['artifact']['sha256']:
            raise ContrastUnavailable('Primary artifact bytes changed')
        candidates[method] = expected
    if matched_candidates(candidates) != value['component_identities']:
        raise ContrastUnavailable('Matched component identity union changed')
    if sha(value['private_cohort']['path']) != value['private_cohort']['sha256']:
        raise ContrastUnavailable('Frozen private challenge cohort changed')
    return value, external


def frozen_rows(plan):
    rows = json.loads(Path(plan['private_cohort']['path']).read_text())
    labels = defaultdict(set)
    for row in rows:
        labels[row['speaker_id']].add(row['label'])
        if (row.get('dataset') != 'voxforge-pt' or not str(row.get('license', '')).startswith('GPL-') or
                row.get('label') not in LABELS or not isinstance(row.get('audio_sha256'), str) or len(row['audio_sha256']) != 64):
            raise ContrastUnavailable('Frozen source/rights/hash/label metadata invalid')
    counts = {label: {'clips': sum(r['label'] == label for r in rows),
                     'accounts': len({r['speaker_id'] for r in rows if r['label'] == label})} for label in LABELS}
    if (len(rows) != 830 or len({r['id'] for r in rows}) != 830 or len({r['audio_sha256'] for r in rows}) != 830 or
            len(labels) != 92 or any(len(v) != 1 for v in labels.values()) or counts != plan['cohort']['by_label'] or
            digest([r['id'] for r in rows]) != plan['cohort']['ordered_id_digest']):
        raise ContrastUnavailable('All original830 source rows/account labels/order required; no filtering')
    return rows


def cache_key(identity, row):
    segment = json.dumps({'start': row.get('start', 0), 'end': row.get('end')}, sort_keys=True)
    return hashlib.sha256((json.dumps(identity, sort_keys=True) + row['audio_sha256'] + segment).encode()).hexdigest()


def read_component_cache(rows, identity, cache_dir):
    name = identity['feature']; width = WIDTHS[name]; matrix = []; objects = []
    for row in rows:
        key = cache_key(identity, row); path = Path(cache_dir) / (key + '.npz'); sidecar = path.with_suffix('.json')
        if not path.is_file() or not sidecar.is_file(): raise ContrastUnavailable('Required cached frontend row missing; no computation allowed')
        if json.loads(sidecar.read_text()) != identity: raise ContrastUnavailable('Cached frontend identity sidecar differs')
        object_sha = sha(path)
        with np.load(path, allow_pickle=False) as saved: value = saved['features']
        if sha(path) != object_sha: raise ContrastUnavailable('Cached frontend object changed while reading')
        if value.dtype != np.float32 or value.shape != (width,) or not np.isfinite(value).all():
            raise ContrastUnavailable('Cached frontend row shape/dtype/finiteness invalid')
        matrix.append(value); objects.append((key, object_sha, sha(sidecar)))
    return np.stack(matrix), dict(feature=name, rows=len(rows), computed=0, cache_hits=len(rows),
        identity=identity, ordered_cache_keys_digest=digest([item[0] for item in objects]), ordered_cache_objects_digest=digest(objects),
        reader='Frozen identity+sourceSHA+segment npz reader; no source audio/model/worker access')


@contextmanager
def strict_cache_only():
    from . import features, feature_dispatch, extended_features, mlx_features, calibration
    import huggingface_hub
    calls = Counter()
    def deny(name):
        def fail(*args, **kwargs):
            calls[name] += 1
            raise ContrastUnavailable('Cache-only contrast forbids ' + name)
        return fail
    with ExitStack() as stack:
        for module, name in ((features, '_FrozenEncoder'), (features, '_audio'), (features, '_digest'),
            (features, 'build_features'), (feature_dispatch, 'build_features'), (extended_features, 'build_features'),
            (mlx_features, '_execute'), (mlx_features, '_runtime'), (mlx_features, 'build_qwen_features'),
            (calibration, 'fit_temperature'), (calibration, 'choose_abstention_threshold'),
            (huggingface_hub.HfApi, 'model_info'), (huggingface_hub, 'hf_hub_download'), (huggingface_hub, 'snapshot_download'),
            (subprocess, 'Popen'), (subprocess, 'run'), (subprocess, 'check_output')):
            stack.enter_context(patch.object(module, name, side_effect=deny(name)))
        yield calls


def environment():
    expected = {key: '1' for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
        'VECLIB_MAXIMUM_THREADS', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')}
    expected.update(PTDIALECT_DEVICE='cpu', CUDA_VISIBLE_DEVICES='')
    if any(os.environ.get(key) != value for key, value in expected.items()):
        raise ContrastUnavailable('Explicit one-thread CPU/offline cache-only environment required')
    return expected


def worker(plan_file, output, *, allocation_tag=''):
    if not allocation_tag.strip(): raise ContrastUnavailable('Explicit cheap-head allocation tag required')
    if Path(output).exists(): raise FileExistsError('Preserve earlier comparison attempt')
    start = time.monotonic(); result = dict(schema='external-primary-contrast-result-v1', status='running',
        started_at=utcnow(), code_commit=revision(), plan=bind(plan_file), allocation_tag=allocation_tag,
        quality_scored=False, selection_changed=False)
    result.update(component_cache_audit=[], forbidden_calls={})
    write_json(output, result)
    try:
        result['environment'] = environment(); plan, external = load_plan(plan_file)
        main_path = Path(plan['external_freeze']['path']).parent / 'result.json'
        main = read_committed_json(main_path)
        if (main.get('status') != 'completed' or main.get('freeze_sha256') != plan['external_freeze']['sha256'] or
                main.get('whole_cohort_clips') != 830 or main.get('artifact_sha256') != external['artifact_sha256']):
            raise ContrastUnavailable('Chosen-deployment whole830 challenge must complete first')
        rows = frozen_rows(plan)
        from .inference import load_detector, _probabilities
        from .external_challenge import validate_artifact
        probabilities, thresholds, audits = {}, {}, result['component_cache_audit']
        with strict_cache_only() as calls:
            components = {}
            for name, identity in plan['component_identities'].items():
                components[name], audit = read_component_cache(rows, identity, '.artifacts/features'); audits.append(audit)
            for method in METHODS:
                item = plan['candidates'][method]; artifact, actual = load_detector(item['artifact']['path'])
                if actual != item['artifact']['sha256'] or artifact.get('calibration_identity') != item['expected']['calibration_identity']:
                    raise ContrastUnavailable('Loaded canonical artifact/calibration identity differs')
                pins, threshold = validate_artifact(artifact, item['expected'])
                if pins != item['feature_revisions'] or artifact.get('duration') != 10 or artifact.get('feature_width') != item['feature_width']:
                    raise ContrastUnavailable('Loaded canonical feature width/duration/pins differ')
                matrix = np.concatenate([components[name] for name in COMPONENTS[method]], axis=1)
                def no_fit(*args, **kwargs):
                    calls['head_fit'] += 1
                    raise ContrastUnavailable('No head fitting allowed')
                with patch.object(artifact['estimator'], 'fit', side_effect=no_fit):
                    probabilities[method] = np.asarray([_probabilities(artifact, matrix[i:i+1])[0] for i in range(len(rows))])
                thresholds[method] = threshold; del artifact, matrix
            if calls: raise ContrastUnavailable('Forbidden execution path was attempted')
        # No quality is computed until all830 outputs for all three methods exist.
        from .metrics import detection_metrics, deployed_detection_metrics, bootstrap_f1
        y = np.asarray([LABELS.index(r['label']) for r in rows]); groups = [r['speaker_id'] for r in rows]
        scores = {}
        for method in METHODS:
            p, cutoff = probabilities[method], thresholds[method]
            scores[method] = dict(labeled_fraction=.8, seed=42, duration_seconds=10,
                artifact_sha256=plan['candidates'][method]['artifact']['sha256'], threshold=cutoff,
                closed_set_metrics=detection_metrics(y, p, groups, LABELS),
                deployed_metrics=deployed_detection_metrics(y, p, groups, LABELS, cutoff),
                closed_set_interval=bootstrap_f1(y, p, groups, LABELS, n=1000, seed=42),
                deployed_interval=bootstrap_f1(y, p, groups, LABELS, n=1000, seed=42, threshold=cutoff))
        aliases = {group: f'account-{i:03}' for i, group in enumerate(sorted(set(groups)))}
        result.update(status='completed', quality_scored=True, whole_cohort_clips=830, accounts=92, pt_PT_accounts=2,
            labels=LABELS, methods=scores, component_cache_audit=audits, forbidden_calls=dict(calls),
            training_digest=plan['candidates']['D38']['matched_population']['training_digest'],
            calibration_identity=plan['candidates']['D38']['expected']['calibration_identity'],
            main_deployment_context=dict(plan['main_deployment_context'], result=bind(main_path), metrics_not_pooled=True),
            anonymous_predictions=[dict(row=i, account=aliases[row['speaker_id']], reference=row['label'],
                methods={method: dict(probabilities=probabilities[method][i].tolist(), accepted=bool(probabilities[method][i].max() >= thresholds[method])) for method in METHODS}) for i, row in enumerate(rows)],
            policy_retrained=False, calibration_refitted=False, source_audio_opened=False, frontend_recomputed=False,
            latency_note='Cached head-only comparison timing is not deployment frontend latency; no zero-cost frontend claim.',
            interpretation='Matched original-primary.8 artifacts on one external830 cohort; only2pt-PTaccounts. Chosen deployment budget1 is separate; no external reselection.')
    except Exception as exc:
        result.update(status='blocked_cache_only' if isinstance(exc, ContrastUnavailable) else 'failed',
                      quality_scored=False, error_type=type(exc).__name__, error=str(exc))
        if 'calls' in locals(): result['forbidden_calls'] = dict(calls)
    result.update(finished_at=utcnow(), wall_seconds=time.monotonic()-start); write_json(output, result)
    return result


def run(plan_file, output_root='results/external-primary-comparison', *, allocation_tag=''):
    if not allocation_tag.strip(): raise ContrastUnavailable('Explicit cheap-head allocation required')
    environment(); load_plan(plan_file)
    directory = Path(output_root) / sha(plan_file)[:16] / ('attempt-' + uuid4().hex)
    directory.mkdir(parents=True); destination = directory / 'result.json'
    private = Path('.artifacts/external-primary-comparison') / directory.name; private.mkdir(parents=True)
    from .native_campaign_watchdog import run as supervise
    command = [sys.executable, '-m', 'ptdialect.external_primary_comparison', 'worker', str(plan_file), str(destination), '--allocation-tag', allocation_tag]
    with (private/'stdout.log').open('w') as stdout, (private/'stderr.log').open('w') as stderr:
        guard = supervise(command, stdout, stderr, environment=os.environ.copy(), timeout_seconds=600,
                          rss_limit_bytes=10*1024**3, checkpoint=private/'watchdog.json')
    if destination.exists(): result = json.loads(destination.read_text())
    else: result = dict(status='failed', quality_scored=False, plan=bind(plan_file), error='Worker did not produce a complete aggregate')
    if guard.get('status') != 'completed' or result.get('status') != 'completed':
        preserved = private/'worker-before-finalization.json'
        if destination.exists(): preserved.write_bytes(destination.read_bytes())
        result = dict(schema='external-primary-contrast-result-v1', status='failed_guarded_attempt', quality_scored=False,
            plan=bind(plan_file), error=result.get('error', 'Worker/guard incomplete; no partial comparison quality'),
            worker_status=result.get('status'),worker_error_type=result.get('error_type'),
            private_original_result_sha256=sha(preserved) if preserved.exists() else None)
    result['watchdog'] = guard; write_json(destination, result); return result, destination


def main():
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest='mode', required=True)
    plan = sub.add_parser('plan'); plan.add_argument('selection_file'); plan.add_argument('external_freeze'); plan.add_argument('output')
    for mode in ('run', 'worker'):
        command = sub.add_parser(mode); command.add_argument('plan_file'); command.add_argument('--allocation-tag', required=True)
        if mode == 'worker': command.add_argument('output')
        else: command.add_argument('--output-root', default='results/external-primary-comparison')
    args = vars(parser.parse_args()); mode = args.pop('mode')
    value = create_plan(**args) if mode == 'plan' else worker(**args) if mode == 'worker' else run(**args)[0]
    print(json.dumps({key: value[key] for key in ('schema', 'status', 'quality_scored') if key in value}))
    if mode != 'plan' and value.get('status') != 'completed': raise SystemExit(2)


if __name__ == '__main__': main()
