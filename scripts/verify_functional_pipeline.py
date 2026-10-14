"""Verify fixed65s execution/coverage from retained evidence; no accuracy scoring."""
import argparse
import json
import math
from pathlib import Path

from ptdialect.io import read_committed_json, revision, utcnow, write_json
from ptdialect.native_quality_queue import sha
from ptdialect.pipeline_policy import load_policy, select_asr

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('guard_file')
args = parser.parse_args()
raw_path = Path('.artifacts/inference/national-65s.v1.json')
policy_path = Path('results/pipelines/national.v1/policy.json')
fixture_path = Path('results/data/functional-librivox-sequential.json')
destination = Path('results/functional-pipeline/national-65s.v1.json')
if destination.exists():
    raise FileExistsError('Keep every validation record immutable')
report = dict(schema='functional-national-pipeline-verification-v1', status='checking',
    code_commit=revision(), created_at=utcnow(), quality_evaluated=False,
    scope='Fixed unlabeled continuous65s fixture. Coverage/identity/execution only; no dialect, ASR or English accuracy.')
try:
    raw = json.loads(raw_path.read_text())
    fixture = read_committed_json(fixture_path)
    policy = load_policy(policy_path)
    process = read_committed_json(args.guard_file)['guard']
    assert process['status'] == 'completed' and process['process_exit_code'] == 0
    assert process['cleanup']['complete'] and not process['surviving_owned_pids']
    assert raw['status'] == 'completed' and raw['stage'] == 'complete'
    assert raw['input_audio_sha256'] == fixture['audio_sha256'] == sha(fixture['path'])
    assert raw['detector']['artifact_sha256'] == policy['detector_binding']['artifact_sha256']
    assert raw['composite_pipeline']['policy_sha256'] == sha(policy_path)
    assert math.isclose(raw['audio_duration'], 65., abs_tol=1e-9)
    expected = [[0, 30], [30, 60], [60, 65]]
    chunks = raw['chunks']
    assert [[c['start'], c['end']] for c in chunks] == expected
    assert all(isinstance(c['portuguese'], str) and isinstance(c['english'], str) for c in chunks)
    candidate, _, _ = select_asr(policy, raw['detection']['label'])
    assert raw['asr']['sha256'] == candidate['pins']['sha256']
    directory = Path(raw['asr']['evidence_root']).resolve()
    assert directory.is_relative_to((Path.cwd()/'.artifacts/native-adapters').resolve())
    calls = sorted(directory.glob('call-*/adapter-call.json'))
    spoken = [c for c in chunks if not c['asr_skipped_numerical_silence']]
    assert len(calls) == len(spoken) == 3
    evidence = []
    for path, chunk in zip(calls, spoken):
        call = json.loads(path.read_text())
        native_path = Path(call['report_path'])
        native = json.loads(native_path.read_text())
        assert call['status'] == native['status'] == 'completed'
        assert call['samples'] == round((chunk['end']-chunk['start'])*16000)
        assert native['process_exit_code'] == 0 and native['metal_acceleration_claim'] is True
        assert native['model']['sha256'] == candidate['pins']['sha256']
        assert native['predictions'][0]['text'] == chunk['portuguese']
        evidence.append(dict(adapter_call_sha256=sha(path), native_report_sha256=sha(native_path)))
    assert policy['english']['type'] == 'text_mt'
    assert raw['translation']['model_id'] == policy['english']['model_id']
    assert raw['translation']['revision'] == policy['english']['revision']
    report.update(status='verified_functional_only', seconds=65, chunk_boundaries_seconds=expected,
        actual_native_asr_calls=3, actual_native_metal_verified=True, private_native_evidence=evidence,
        selected_english_model=raw['translation']['model_id'], empty_portuguese_chunks=sum(not c['portuguese'].strip() for c in chunks),
        empty_english_chunks=sum(not c['english'].strip() for c in chunks), wall_seconds=raw['wall_seconds'],
        word_timestamps_validated=False, reference_accuracy_available=False, model_policy_reselected=False,
        bindings={str(p): sha(p) for p in [raw_path, policy_path, fixture_path, Path(args.guard_file)]})
except Exception as exc:
    report.update(status='failed_functional_verification', error_type=type(exc).__name__, error=str(exc))
write_json(destination, report)
print(json.dumps({k: report[k] for k in ('status', 'seconds', 'actual_native_asr_calls', 'error') if k in report}))
if report['status'] != 'verified_functional_only':
    raise SystemExit(2)
