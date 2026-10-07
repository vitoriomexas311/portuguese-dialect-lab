"""Coordinator-only two-training-clip medium probe with time/RSS watchdog."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from .io import digest, read_jsonl, revision, utcnow, write_json
from .stage_medium import FILES, MODEL_ID, PIN, sha256


def _worker(manifest, output, cache):
    # Offline flags are set by the parent before the runtime imports below.
    from huggingface_hub import hf_hub_download
    for name in FILES:
        hf_hub_download(MODEL_ID, name, revision=PIN, local_files_only=True, token=False)
    import numpy as np
    from . import features
    from .model_variants import scoped_feature_models, helper_sha256
    from .runner import inference_records
    rows = read_jsonl(manifest)
    training = sorted((r for r in rows if r['split'] == 'train'),
                      key=lambda r: (-min(float(r['duration']), 10), r['id']))
    selected = training[:2]
    if len(selected) != 2:
        raise ValueError('Two training clips required; no dev/test audio fallback')
    cohort = [r for r in rows if r['split'] in {'train', 'dev'}]
    report = dict(status='probe_running', started_at=utcnow(), code_commit=revision(),
        implementation_sha256=sha256(__file__), model_id=MODEL_ID, revision=PIN,
        feature_override_helper_sha256=helper_sha256(), manifest_sha256=sha256(manifest),
        selected_training_id_hashes=[digest(r['id'])[:20] for r in selected], selected_training_digest=digest([r['id'] for r in selected]),
        cohort_train_dev_rows=len(cohort), cohort_train_dev_duration_capped=sum(min(float(r['duration']), 10) for r in cohort),
        sampling='Two longest duration-capped training clips, then stable ID; no quality scores and no dev/test audio',
        scope='Resource pilot, not a dialect benchmark or >=100-row deployment-cost estimate')
    write_json(output, report)
    with scoped_feature_models({'whisper': MODEL_ID}, 10):
        features.MODEL_REVISIONS[MODEL_ID] = PIN
        identity = features._identity('whisper')
        identity_json = json.dumps(identity, sort_keys=True)
        sanitized = inference_records(selected)
        keys = []
        for record in sanitized:
            segment = json.dumps({'start': record.get('start', 0), 'end': record.get('end')}, sort_keys=True)
            keys.append(hashlib.sha256((identity_json + sha256(record['path']) + segment).encode()).hexdigest())
        if any((Path(cache) / (key + '.npz')).exists() for key in keys):
            raise ValueError('Resource gate requires two uncached clips; preserve cache, choose a fresh pilot namespace')
        report.update(feature_identity=identity, feature_cache_keys=keys, feature_width=2048)
        write_json(output, report)
        matrix, ids = features.build_features(sanitized, 'whisper', cache)
        if matrix.shape != (2, 2048) or not np.isfinite(matrix).all() or ids != [r['id'] for r in selected]:
            raise ValueError('Probe feature dimensions/IDs invalid')
    event = json.loads((Path(cache) / 'events.jsonl').read_text().splitlines()[-1])
    if event['computed'] != 2 or event['processed_audio_seconds'] <= 0:
        raise ValueError('Probe must measure two real uncached extractions')
    report.update(status='probe_completed', finished_at=utcnow(), feature_event=event,
        projected_train_dev_inference_seconds_by_rows=event['inference_seconds'] / 2 * len(cohort),
        projected_train_dev_inference_seconds_by_audio=event['real_time_factor'] * report['cohort_train_dev_duration_capped'],
        projection_caveat='Two samples only. Whisper pads to30s, so the row-count projection is more appropriate than audio-scaled extrapolation; excludes load/I/O/head overhead.')
    write_json(output, report)


def probe(manifest, output, cache, timeout=300, memory_gib=10):
    if not 0 < timeout <= 300 or not 0 < memory_gib <= 10:
        raise ValueError('Gate may not exceed300s or10GiB')
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Do not overwrite resource evidence')
    output.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PTDIALECT_DEVICE='cpu',
               OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
    command = [sys.executable, '-m', 'ptdialect.checkpoint_probe', '--worker', '--manifest', str(Path(manifest).resolve()),
               '--output', str(output), '--cache', str(Path(cache).resolve())]
    started, peak, reason = time.monotonic(), 0, None
    with output.with_suffix('.log').open('w') as log:
        child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        while child.poll() is None:
            rss = subprocess.run(['ps', '-o', 'rss=', '-p', str(child.pid)], capture_output=True, text=True, check=False).stdout.strip()
            if rss:
                peak = max(peak, int(rss) * 1024)
            if peak > memory_gib * 1024 ** 3:
                reason = 'sampled_memory_limit'
            elif time.monotonic() - started > timeout:
                reason = 'wall_time_limit'
            if reason:
                os.killpg(child.pid, signal.SIGKILL)
                break
            time.sleep(.25)
        code = child.wait()
    report = json.loads(output.read_text()) if output.exists() else dict(model_id=MODEL_ID, revision=PIN)
    passed = code == 0 and report.get('status') == 'probe_completed' and reason is None
    report.update(status='probe_passed' if passed else ('timed_out' if reason == 'wall_time_limit' else 'probe_failed'),
        gate=dict(timeout_seconds=timeout, memory_limit_bytes=int(memory_gib * 1024 ** 3),
                  sampled_peak_rss_bytes=peak, sampling_interval_seconds=.25, elapsed_seconds=time.monotonic()-started,
                  reason=reason, exit_code=code, memory_scope='Worker RSS sampled by OS ps; transient peaks between samples and descendants are not measured'),
        quality_evaluated=False, finished_at=utcnow())
    write_json(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--cache', default='.artifacts/features')
    parser.add_argument('--timeout', type=float, default=300)
    parser.add_argument('--memory-gib', type=float, default=10)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = vars(parser.parse_args())
    if args.pop('worker'):
        args.pop('timeout'); args.pop('memory_gib')
        _worker(**args)
    else:
        report = probe(**args)
        print(json.dumps({key: report[key] for key in ('status', 'model_id', 'revision', 'gate')}, indent=2))
        if report['status'] != 'probe_passed':
            raise SystemExit(2)


if __name__ == '__main__':
    main()
