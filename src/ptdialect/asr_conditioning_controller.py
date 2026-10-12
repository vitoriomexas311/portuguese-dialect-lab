"""Future DEV-only ASR selection, detector maps and controlled prompt/routing jobs.

Preparation is explicit: importing this module does not select a model, open an
artifact, extract features, decode audio or inspect sealed English references.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from . import asr_study, routing_study
from .benchmark import benchmark_identity, validate_isolation
from .downstream_comparison import align, compare
from .io import digest, read_committed_json, read_jsonl, revision, utcnow, write_json, write_jsonl
from .native_quality_queue import cohort_identity, selected, sha

METRIC = 'speaker_then_label_macro_normalized_wer'
CANDIDATES = ('large-v3', 'medium', 'parakeet', 'qwen3-asr-0.6b', 'small')
PROTOCOL = 'configs/asr-conditioning-protocol.v1.json'
SOURCES = ('asr_conditioning_controller.py', 'asr_study.py', 'routing_study.py',
           'downstream_comparison.py', 'inference.py', 'extended_features.py',
           'features.py', 'model_variants.py', 'calibration.py', 'runner.py')


def source_pins():
    return {name: sha(Path(__file__).with_name(name)) for name in SOURCES}


def fresh(path):
    if Path(path).exists():
        raise FileExistsError('Evidence is immutable; choose a new output')


def bound(path):
    value = read_committed_json(path)
    return value, {'path': str(path), 'sha256': sha(path)}


def verify_bound(item):
    value = read_committed_json(item['path'])
    if sha(item['path']) != item['sha256']:
        raise ValueError('Committed evidence identity changed')
    return value


def complete_generic(report, rows, cohort, expected_rows):
    """Verify all predictions and recompute scores, including genuine empty text."""
    if (report.get('status') != 'completed' or report.get('split') != 'dev'
            or report.get('condition') != 'generic' or report.get('task') != 'transcribe'
            or report.get('translator') is not None or report.get('maximum_per_label') != 50
            or report.get('clip_duration_range_seconds') != [3, 10]
            or any(report.get(k) != cohort[k] for k in
                   ('benchmark_identity', 'study_identity', 'evaluation_digest', 'clips'))):
        raise ValueError('Require complete generic ASR on the exact matched DEV cohort')
    if len(rows) != len(expected_rows) or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Incomplete or duplicate generic ASR predictions')
    expected = {r['id']: r for r in expected_rows}
    if set(expected) != {r['id'] for r in rows}:
        raise ValueError('Generic ASR IDs differ from the fixed cohort')
    for row in rows:
        record = expected[row['id']]
        if (not isinstance(row.get('prediction'), str) or row.get('prompt') is not None
                or row.get('task') != 'transcribe' or row.get('reference_pt') != record.get('text')
                or row.get('speaker_id') != record['speaker_id'] or row.get('label') != record['label']):
            raise ValueError('Prediction/reference provenance or generic prompt differs')
    scores = asr_study.asr_metrics(rows)
    if (scores.get('status') != 'measured' or scores.get('clips') != len(expected_rows)
            or not math.isfinite(scores[METRIC]) or scores != report.get('asr_metrics')):
        raise ValueError('Saved ASR metrics differ from complete actual predictions')
    model = report.get('model')
    expected_backend = ('mlx-qwen3-asr/metal' if model == 'qwen3-asr-0.6b'
                        else 'nemo/metal' if model == 'parakeet' else 'whisper.cpp/metal')
    if model not in CANDIDATES or report.get('backend') != expected_backend:
        raise ValueError('Unexpected generic candidate/backend')
    if expected_backend == 'whisper.cpp/metal' and report.get('beam_size') != 5:
        raise ValueError('Whisper generic baseline must use beam5')
    if model == 'qwen3-asr-0.6b':
        counts = report.get('progress_counts', {})
        if counts.get('requested_clips') != len(rows) or counts.get('completed_clips') != len(rows):
            raise ValueError('Incomplete Qwen generic progress')
        runs = report.get('native_runs', [])
        if len(runs) != 1 or runs[0].get('identity') != report.get('runtime_identity'):
            raise ValueError('Missing exact Qwen runtime identity')
        run = runs[0]; guard = run.get('worker_guard', {})
        # Actual worker proof is retained privately when public progress is sanitized.
        if (run.get('status') != 'completed' or guard.get('exit_code') != 0
                or guard.get('reason') is not None or not report.get('runtime_identity')):
            raise ValueError('Qwen generic lacks complete guarded runtime execution')
        import json
        actual = json.loads((Path(report['private_output']) / 'batch/result.json').read_text())
        progress = actual.get('worker_progress', {})
        if (actual.get('identity') != report['runtime_identity'] or actual.get('status') != 'completed'
                or actual.get('worker_guard') != guard or actual.get('cached_clips') != 0
                or progress.get('status') != 'completed' or progress.get('metal_peak_allocated_bytes', 0) <= 0
                or [r.get('id') for r in actual.get('predictions', [])] != [r['id'] for r in rows]
                or [r.get('text') for r in actual.get('predictions', [])] != [r['prediction'] for r in rows]):
            raise ValueError('Qwen lacks complete matching actual Metal worker proof')
    else:
        runs = report.get('native', [])
        if len(runs) != 1 or any(r.get('status') != 'completed'
                or r.get('process_exit_code') != 0 or r.get('metal_acceleration_claim') is not True for r in runs):
            raise ValueError('Native generic lacks actual complete Metal proof')
    return scores


def prepare(manifest, evidence, native_plan, output, prompt_file):
    """Select only after every one of the five fixed candidates is measured."""
    fresh(output)
    plan, plan_binding = bound(native_plan)
    protocol, protocol_binding = bound(PROTOCOL)
    if protocol.get('schema')!='asr-conditioning-protocol-v1' or protocol.get('generic_candidates')!=list(CANDIDATES):
        raise ValueError('Committed five-candidate protocol required')
    cohort = cohort_identity(manifest)
    records = read_jsonl(manifest); expected = selected(records)
    prompts, prompt_binding = bound(prompt_file)
    if set(prompts) != {r['label'] for r in expected} or any(not isinstance(p, str) or not p for p in prompts.values()):
        raise ValueError('Prompt map must cover exactly the supported corpus labels')
    reports, rows, bindings, runtime = {}, {}, {}, {}
    for path in evidence:
        report, binding = bound(path); model = report.get('model')
        if model in reports:
            raise ValueError('Duplicate generic candidate; repeated runs cannot stand in for methods')
        predictions = Path(report['private_output']) / 'predictions.jsonl'
        values = read_jsonl(predictions)
        complete_generic(report, values, cohort, expected)
        reports[model] = report; rows[model] = values
        bindings[model] = dict(binding, predictions=str(predictions), predictions_sha256=sha(predictions))
        if model == 'qwen3-asr-0.6b':
            from .selected_runtime import asr_pins
            candidate = dict(backend='mlx-qwen3-asr', model=model, device='mlx-metal',
                             pins=asr_pins(report['runtime_identity']))
        else:
            candidate = plan['candidates'][model]['candidate']
        from .english_batch_runtime import native_snapshot, speech_snapshot
        actual = speech_snapshot(candidate)  # Metadata/file verification only; no neural loads.
        if model == 'qwen3-asr-0.6b':
            if actual['identity'] != report['runtime_identity']:
                raise ValueError('Measured Qwen runtime differs from current immutable candidate')
        else:
            run = report['native'][0]
            if native_snapshot({'model': run['model'], 'runtime': run['runtime']}, candidate) != actual:
                raise ValueError('Measured native build/weights differ from the candidate')
        runtime[model] = dict(candidate=candidate, snapshot=actual)
    if set(reports) != set(CANDIDATES):
        raise ValueError('All five actual generic candidates are required before selection')
    # Fixed lexical candidate name breaks exact WER ties; cache/load times cannot pick quality winners.
    global_model = min(reports, key=lambda k: (reports[k]['asr_metrics'][METRIC], k))
    whisper = min(('small', 'medium', 'large-v3'), key=lambda k: (reports[k]['asr_metrics'][METRIC], k))
    labels = sorted(prompts)
    routes = {label: min(reports, key=lambda k: (
        reports[k]['asr_metrics']['per_label'][label]['speaker_macro_normalized_wer'], k)) for label in labels}
    result = dict(schema='asr-conditioning-plan-v1', created_at=utcnow(), code_commit=revision(),
        sources=source_pins(), manifest=str(manifest), manifest_sha256=sha(manifest), cohort=cohort,
        generic_evidence=bindings, runtime=runtime, native_plan=plan_binding, prompts=prompt_binding,
        protocol=protocol_binding,
        global_model=global_model, prompt_model=whisper, routes=routes, split='dev',
        selection_rule='minimum speaker-then-label macro normalized WER; exact ties lexical candidate name',
        wrong_label_order=labels, model_jobs_executed=False,
        english_scope='Generic English evidence cannot validate a conditioned/routed cascade; actual matching CoVoST DEV50 outputs required before English selection.')
    write_json(output, result)
    return result


def validate_plan(path):
    plan = read_committed_json(path)
    if plan.get('schema') != 'asr-conditioning-plan-v1' or plan.get('split') != 'dev' or plan.get('sources') != source_pins():
        raise ValueError('Committed conditioning plan/source mismatch')
    if sha(plan['manifest']) != plan['manifest_sha256'] or cohort_identity(plan['manifest']) != plan['cohort']:
        raise ValueError('Conditioning DEV cohort changed')
    verify_bound(plan['prompts']); verify_bound(plan['native_plan']); verify_bound(plan['protocol'])
    if set(plan['generic_evidence']) != set(CANDIDATES):
        raise ValueError('Five matched generic candidates required')
    for binding in plan['generic_evidence'].values():
        verify_bound(binding)
        if sha(binding['predictions']) != binding['predictions_sha256']:
            raise ValueError('Measured generic predictions changed')
    return plan


def calibration_cohort(records, labels):
    rows=[r for r in records if r['split']=='dev' and r['label'] in labels]
    return dict(ordered_id_digest=digest([r['id'] for r in rows]),
        ordered_speaker_digest=digest([r['speaker_id'] for r in rows]),
        speaker_set_digest=digest(sorted({r['speaker_id'] for r in rows})),
        clips=len(rows),speakers=len({r['speaker_id'] for r in rows}),
        benchmark_identity=benchmark_identity(records),split='dev',
        scope='All eligible development rows; no test labels fit calibration')


def detector_binding(plan_file, selection_file, detector_report, canonical_manifest, training_manifest, output):
    """Bind a completed canonical test artifact; no test score participates in ASR choice."""
    fresh(output); plan = validate_plan(plan_file)
    freeze, selection_binding = bound(selection_file)
    report, report_binding = bound(detector_report)
    canonical = read_jsonl(canonical_manifest); trained = read_jsonl(training_manifest)
    validate_isolation(canonical); validate_isolation(trained)
    method = report.get('method_id'); recipe = freeze.get('test_recipe', {})
    if (report.get('status') != 'completed' or report.get('evaluation_split') != 'test'
            or report.get('seed') != 42 or report.get('condition_seconds') != 10
            or method != freeze.get('validation_winner') or method not in freeze.get('finalists', [])
            or report.get('selection_freeze') != freeze or report.get('labeled_fraction') != recipe.get('labeled_fraction')
            or benchmark_identity(trained) != freeze.get('benchmark_identity')
            or report.get('benchmark_identity') != freeze.get('benchmark_identity')):
        raise ValueError('Require frozen selected seed42/10 canonical detector after its held-out test')
    # Training-only augmentation is allowed; unchanged original DEV/TEST IDs, bytes,
    # reference provenance and grouping must be proved, rather than assumed.
    for split in ('dev', 'test'):
        left = sorted((r for r in canonical if r['split'] == split), key=lambda r: r['id'])
        right = sorted((r for r in trained if r['split'] == split), key=lambda r: r['id'])
        if benchmark_identity(left) != benchmark_identity(right):
            raise ValueError('Augmentation must preserve exact canonical DEV/TEST identity')
    if cohort_identity(canonical_manifest) != plan['cohort']:
        raise ValueError('Detector canonical DEV differs from matched ASR DEV')
    from .inference import load_detector
    artifact, artifact_sha = load_detector(report['model_artifact'])
    if artifact_sha != report.get('model_artifact_sha256'):
        raise ValueError('Detector artifact hash differs from committed evidence')
    expected_labels=sorted({r['label'] for r in selected(canonical)})
    if artifact['labels'] != report.get('labels') or artifact['labels'] != expected_labels:
        raise ValueError('Detector labels differ from the frozen selection')
    for key in ('training_digest', 'code_commit', 'feature', 'temperature', 'abstention_threshold', 'calibration_identity'):
        if artifact.get(key) != report.get(key):
            raise ValueError('Detector artifact differs from committed calibration/training evidence: ' + key)
    from .runner import labeled_pool_split
    from .benchmark import balanced_subset
    labels = artifact['labels']
    train = balanced_subset([r for r in trained if r['split'] == 'train' and r['label'] in labels],
                            recipe['maximum_per_label_train'], seed=42)
    labeled, _ = labeled_pool_split(train, recipe['labeled_fraction'], 42)
    if digest([r['id'] for r in labeled]) != artifact['training_digest'] or artifact['duration'] != 10:
        raise ValueError('Detector training population/duration differs from frozen canonical recipe')
    calibration = [r for r in trained if r['split'] == 'dev' and r['label'] in labels]
    calibration_identity = calibration_cohort(trained,labels)
    if artifact.get('calibration_identity') != calibration_identity:
        raise ValueError('Detector lacks the exact stored canonical DEV calibration identity')
    temperature = artifact.get('temperature', {}); threshold = artifact.get('abstention_threshold', {})
    if (temperature.get('clips') != len(calibration) or temperature.get('speakers') != len({r['speaker_id'] for r in calibration})
            or not isinstance(temperature.get('T'), (int, float)) or not math.isfinite(temperature['T']) or temperature['T'] <= 0
            or not isinstance(threshold.get('threshold'), (int, float)) or not 0 <= threshold['threshold'] <= 1.01):
        raise ValueError('Stored temperature/threshold and exact DEV calibration support required')
    value = dict(schema='asr-detector-binding-v1', conditioning_plan={'path': str(plan_file), 'sha256': sha(plan_file)},
        selection=selection_binding, detection_test_evidence=report_binding,
        detector_artifact=report['model_artifact'], detector_artifact_sha256=artifact_sha,
        canonical_manifest=str(canonical_manifest), canonical_manifest_sha256=sha(canonical_manifest),
        training_manifest=str(training_manifest), training_manifest_sha256=sha(training_manifest),
        calibration_ordered_ids_digest=digest([r['id'] for r in calibration]), calibration_clips=len(calibration),
        calibration_speakers=len({r['speaker_id'] for r in calibration}), temperature=temperature, threshold=threshold,
        calibration_identity=calibration_identity,
        calibration_limit='Reused DEV calibration/model-selection speakers imply optimistic diagnostics; no independent calibration claim.',
        created_at=utcnow(), code_commit=revision(), source_pins=source_pins())
    write_json(output, value); return value


def map_predictions(binding_file, output, evidence_output, *, allocated_model=False):
    """Feature extraction receives no labels, corpus transcripts or speaker fields."""
    if not allocated_model:
        raise ValueError('Detector feature extraction needs explicit sole-model compute allocation')
    fresh(output); fresh(evidence_output)
    binding = read_committed_json(binding_file)
    plan = validate_plan(binding['conditioning_plan']['path'])
    if sha(binding['conditioning_plan']['path']) != binding['conditioning_plan']['sha256'] or binding['source_pins'] != source_pins():
        raise ValueError('Detector map binding/source changed')
    for key in ('canonical_manifest', 'training_manifest'):
        if sha(binding[key]) != binding[key + '_sha256']: raise ValueError('Bound detector data changed')
    verify_bound(binding['selection']); verify_bound(binding['detection_test_evidence'])
    from . import features
    from .extended_features import build_features
    from .inference import load_detector, _pinning, _probabilities, _threshold, waveform_rms, SILENCE_RMS_THRESHOLD
    from .model_variants import helper_sha256, scoped_feature_models
    artifact, actual_sha = load_detector(binding['detector_artifact'])
    if actual_sha != binding['detector_artifact_sha256']: raise ValueError('Frozen detector changed')
    feature = artifact['feature']; pins, _, warnings = _pinning(artifact, feature, False)
    # Frozen winners currently use acoustic/SSL encoders; prohibit corpus-provided
    # hypotheses from crossing this boundary. A later real generator adapter must
    # be added and source-bound if a text/phone winner is selected.
    if feature in {'text_char', 'text_word', 'phone_ngram', 'acoustic_text'}:
        raise ValueError('blocked_data: this map controller has no allocated reference-blind provisional ASR/phone generator')
    if warnings: raise ValueError('Unvalidated detector pinning warnings: ' + str(warnings))
    if artifact.get('feature_override_helper_sha256') not in (None, helper_sha256()):
        raise ValueError('Detector checkpoint override helper changed')
    if feature == 'multi_encoder_qwen':
        from .extended_features import routing_provenance, runtime_provenance, validate_components
        if (artifact.get('feature_routing') != routing_provenance(feature)
                or validate_components(artifact.get('feature_identities', [])) != validate_components(runtime_provenance(10,pins))):
            raise ValueError('Frozen D38 component runtime/source differs from training')
    elif feature == 'qwen_encoder':
        from .mlx_features import identity
        current = identity(10,pins)
        if (artifact.get('feature_versions') != current['versions']
                or artifact.get('feature_implementation_sha256') != current['implementation_sha256']):
            raise ValueError('Frozen Qwen feature runtime/source differs from training')
    elif (artifact.get('feature_versions') != features._versions()
            or artifact.get('feature_implementation_sha256') != sha(features.__file__)):
        raise ValueError('Frozen acoustic/SSL feature runtime/source differs from training')
    rows = selected(read_jsonl(plan['manifest']))
    clean = [{k: r[k] for k in ('id', 'path', 'duration', 'start', 'end') if k in r} for r in rows]
    previous_pins = features.MODEL_REVISIONS; previous_duration = features.MAX_SECONDS
    try:
        features.MODEL_REVISIONS = dict(pins); features.MAX_SECONDS = 10
        with scoped_feature_models(artifact.get('feature_model_overrides', {}), 10):
            # All ASR-study files are whole 3–10s clips. This is the same first
            # <=10s numerical-silence gate used by end-to-end inference, not VAD.
            audible=[waveform_rms(features._audio(r)) > SILENCE_RMS_THRESHOLD for r in clean]
            matrix, ids = build_features(clean, feature, '.artifacts/features')
    finally:
        features.MODEL_REVISIONS = previous_pins; features.MAX_SECONDS = previous_duration
    if ids != [r['id'] for r in clean]: raise ValueError('Detector feature rows misaligned')
    if artifact.get('feature_width') is not None and matrix.shape[1] != artifact['feature_width']:
        raise ValueError('Detector feature width changed')
    cutoff, status = _threshold(artifact, None)
    predictions = {}
    for record, vector, has_signal in zip(clean, matrix, audible):
        probabilities, calibration = _probabilities(artifact, np.asarray([vector]))
        label = artifact['labels'][int(probabilities.argmax())] if probabilities.max() >= cutoff and has_signal else None
        predictions[record['id']] = label
    write_json(output, predictions)
    evidence = dict(schema='audio-only-detector-map-v1', binding={'path': str(binding_file), 'sha256': sha(binding_file)},
        output=str(output), output_sha256=sha(output), map_digest=digest(predictions), clips=len(predictions),
        evaluation_digest=plan['cohort']['evaluation_digest'], detector_artifact_sha256=actual_sha,
        threshold=cutoff, threshold_status=status, calibration=calibration,
        numerical_silence_clips=sum(not v for v in audible), silence_rms_threshold=SILENCE_RMS_THRESHOLD,
        abstentions=sum(v is None for v in predictions.values()), source_pins=source_pins(),
        created_at=utcnow(), code_commit=revision(),
        limitation='Reuses calibration/model-selection DEV; accepted closed-set labels do not establish worldwide dialect coverage.')
    write_json(evidence_output, evidence); return evidence


def checked_map(plan, map_evidence):
    evidence = read_committed_json(map_evidence)
    if (evidence.get('schema') != 'audio-only-detector-map-v1' or evidence.get('source_pins') != source_pins()
            or evidence.get('evaluation_digest') != plan['cohort']['evaluation_digest']):
        raise ValueError('Map provenance does not match the committed conditioning plan')
    binding = verify_bound(evidence['binding'])
    if binding['conditioning_plan']['sha256'] != digest_file_plan(plan, binding['conditioning_plan']['path']):
        raise ValueError('Map came from a different conditioning plan')
    if sha(evidence['output']) != evidence['output_sha256']: raise ValueError('Detector map bytes changed')
    import json
    predictions = json.loads(Path(evidence['output']).read_text())
    ids = [r['id'] for r in selected(read_jsonl(plan['manifest']))]
    if set(predictions) != set(ids) or digest(predictions) != evidence['map_digest']:
        raise ValueError('Detector map must cover every fixed DEV utterance exactly once')
    return predictions, evidence


def digest_file_plan(plan, path):
    if read_committed_json(path) != plan: raise ValueError('Map plan content differs')
    return sha(path)


def verify_prompt_output(plan, report, predictions):
    if (report.get('status')!='completed' or report.get('split')!='dev' or report.get('condition')!='predicted'
            or report.get('task')!='transcribe' or report.get('translator') is not None
            or report.get('backend')!='whisper.cpp/metal' or report.get('beam_size')!=5
            or report.get('maximum_per_label')!=50 or report.get('clip_duration_range_seconds')!=[3,10]
            or report.get('model')!=plan['prompt_model']
            or any(report.get(k)!=plan['cohort'][k] for k in ('benchmark_identity','study_identity','evaluation_digest','clips'))
            or report.get('detector_prediction_map_digest')!=digest(predictions)
            or report.get('prompt_map_digest')!=digest(verify_bound(plan['prompts']))):
        raise ValueError('Actual prompt study does not match the frozen recipe/map')
    prompts=verify_bound(plan['prompts'])
    path=Path(report['private_output'])/'predictions.jsonl';rows=read_jsonl(path)
    generic=read_jsonl(plan['generic_evidence'][plan['global_model']]['predictions'])
    _,ordered=align(generic,rows)
    if (any(not isinstance(row.get('prediction'),str) or row.get('task')!='transcribe'
            or row.get('prompt')!=prompts.get(predictions[row['id']]) for row in ordered)
            or asr_study.asr_metrics(rows)!=report.get('asr_metrics')):
        raise ValueError('Actual prompt texts/references/metrics differ from the detector decisions')
    from .english_batch_runtime import native_snapshot
    runtime=plan['runtime'][plan['prompt_model']]
    runs=report.get('native',[])
    if not runs:raise ValueError('Missing actual prompt runtime proof')
    for run in runs:
        if (run.get('status')!='completed' or run.get('process_exit_code')!=0
                or run.get('metal_acceleration_claim') is not True
                or native_snapshot({'model':run['model'],'runtime':run['runtime']},runtime['candidate'])!=runtime['snapshot']):
            raise ValueError('Actual prompt runtime lacks the frozen complete Metal identity')
    return rows,path


def run_prompt(plan_file, map_evidence, condition, output, *, allocated_model=False):
    if not allocated_model: raise ValueError('Prompt decoding needs explicit sole-model compute allocation')
    if condition not in {'predicted', 'oracle', 'wrong'}: raise ValueError('Only the three committed DEV diagnostic jobs are allowed')
    fresh(output); plan = validate_plan(plan_file); predictions, mapping = checked_map(plan, map_evidence)
    from .english_batch_runtime import speech_snapshot
    candidate = plan['runtime'][plan['prompt_model']]['candidate']
    if speech_snapshot(candidate) != plan['runtime'][plan['prompt_model']]['snapshot']:
        raise ValueError('Chosen Whisper runtime changed')
    report = asr_study.run(plan['manifest'], model=plan['prompt_model'], split='dev',
        condition=condition, task='transcribe', translator=None, beam_size=5, backend='whisper.cpp',
        prompt_file=plan['prompts']['path'], prediction_file=mapping['output'], limit_per_label=50)
    if report.get('status') != 'completed': raise RuntimeError('Prompt study failed; retain original failure evidence')
    prediction_path=Path(report['private_output'])/'predictions.jsonl'
    if condition=='predicted':verify_prompt_output(plan,report,predictions)
    public = Path('results/asr') / (report['run_id'] + '.json')
    result = dict(schema='controlled-asr-prompt-job-v1', plan={'path':str(plan_file),'sha256':sha(plan_file)},
        detector_map={'path':str(map_evidence),'sha256':sha(map_evidence)}, condition=condition,
        actual_asr_report={'path':str(public),'sha256':sha(public)}, status='completed', split='dev',
        private_predictions=str(prediction_path),private_predictions_sha256=sha(prediction_path),
        model=plan['prompt_model'], source_pins=source_pins(), code_commit=revision())
    write_json(output,result);return result


def routing_replay(plan_file, map_evidence, output):
    fresh(output); plan = validate_plan(plan_file); predictions, mapping = checked_map(plan,map_evidence)
    rows = {model:read_jsonl(item['predictions']) for model,item in plan['generic_evidence'].items()}
    first=rows[plan['global_model']]
    for model in rows: first, rows[model] = align(first,rows[model])
    private=Path('.artifacts/controlled-routing')/Path(output).stem
    if private.exists(): raise FileExistsError('Private replay evidence exists')
    result=dict(schema='controlled-asr-routing-v1', split='dev', status='completed',
        plan={'path':str(plan_file),'sha256':sha(plan_file)}, detector_map={'path':str(map_evidence),'sha256':sha(map_evidence)},
        source_pins=source_pins(), global_model=plan['global_model'], routes=plan['routes'], conditions={},
        private_output=str(private), code_commit=revision(), created_at=utcnow(),
        quality_only=True, model_switch_latency_measured=False,
        limitation='Routes fitted and compared on reused DEV; oracle/wrong controls use reference labels; no English conditioning validation.')
    for condition in ('generic','predicted','oracle','wrong'):
        chosen,counts=routing_study.replay(rows,plan['global_model'],plan['routes'],predictions,condition)
        write_jsonl(private/(condition+'.jsonl'),chosen)
        result['conditions'][condition]=dict(asr_metrics=asr_study.asr_metrics(chosen),route_clip_counts=counts)
        if condition!='generic':result['conditions'][condition]['paired_vs_global']=compare(chosen,rows[plan['global_model']],resamples=1000,seed=42)
    # This is evidence, not a deployment freeze. Oracle/wrong can never win.
    result['predicted_route_improves_dev']=result['conditions']['predicted']['asr_metrics'][METRIC] < result['conditions']['generic']['asr_metrics'][METRIC]
    write_json(output,result);return result


def prompt_policy_rows(global_rows, prompt_rows, predictions, supported):
    """Deployable prompt candidate: accepted labels prompt Whisper; None uses global."""
    generic, prompted = align(global_rows, prompt_rows)
    if set(predictions) != {r['id'] for r in generic}:
        raise ValueError('Deployable prompt replay requires every detector decision')
    return [dict(p if predictions[g['id']] in supported else g,
                 prompt_policy_fallback=predictions[g['id']] not in supported)
            for g,p in zip(generic,prompted)]


def freeze_policy(plan_file, map_evidence, predicted_prompt_job, routing_evidence, output):
    """Freeze a Portuguese-ASR policy only; no English validity is implied."""
    fresh(output); plan=validate_plan(plan_file); predictions,_=checked_map(plan,map_evidence)
    prompt=read_committed_json(predicted_prompt_job); replay=read_committed_json(routing_evidence)
    plan_binding={'path':str(plan_file),'sha256':sha(plan_file)}
    map_binding={'path':str(map_evidence),'sha256':sha(map_evidence)}
    for value in (prompt,replay):
        if (value.get('status')!='completed' or value.get('split')!='dev' or value.get('plan')!=plan_binding
                or value.get('detector_map')!=map_binding or value.get('source_pins')!=source_pins()):
            raise ValueError('Policy candidates require completed committed matching DEV provenance')
    if prompt.get('condition')!='predicted' or prompt.get('model')!=plan['prompt_model']:
        raise ValueError('Only reference-blind predicted prompting can compete; oracle/wrong never select')
    report=verify_bound(prompt['actual_asr_report'])
    prompted,prompted_path=verify_prompt_output(plan,report,predictions)
    if str(prompted_path)!=prompt['private_predictions'] or sha(prompted_path)!=prompt['private_predictions_sha256']:
        raise ValueError('Actual prompt prediction bytes changed')
    generic=read_jsonl(plan['generic_evidence'][plan['global_model']]['predictions'])
    prompt_rows=prompt_policy_rows(generic,prompted,predictions,set(plan['wrong_label_order']))
    replay_rows={m:read_jsonl(v['predictions']) for m,v in plan['generic_evidence'].items()}
    # Match routing_replay's deterministic ID order, including per-clip edit
    # arrays; comparing aggregate WER alone would hide changed hypotheses.
    generic,_=align(generic,generic)
    for model in replay_rows: _,replay_rows[model]=align(generic,replay_rows[model])
    routed,_=routing_study.replay(replay_rows,
                                 plan['global_model'],plan['routes'],predictions,'predicted')
    scores={name:asr_study.asr_metrics(rows) for name,rows in
            (('generic',generic),('predicted_prompt',prompt_rows),('predicted_route',routed))}
    if scores['predicted_route']!=replay.get('conditions',{}).get('predicted',{}).get('asr_metrics'):
        raise ValueError('Saved routing scores differ from actual matched replay')
    # Generic wins exact ties. Neither oracle nor wrong-label outcomes enter this comparison.
    order=('generic','predicted_prompt','predicted_route')
    winner=min(order,key=lambda key:(scores[key][METRIC],order.index(key)))
    chosen={'generic':generic,'predicted_prompt':prompt_rows,'predicted_route':routed}[winner]
    private=Path('.artifacts/asr-policy-freezes')/Path(output).stem
    if private.exists():raise FileExistsError('Private policy freeze exists')
    write_jsonl(private/'chosen-dev-predictions.jsonl',chosen)
    result=dict(schema='portuguese-asr-dev-policy-freeze-v1',frozen=True,split='dev',created_at=utcnow(),
        code_commit=revision(),source_pins=source_pins(),plan=plan_binding,detector_map=map_binding,
        prompt_job={'path':str(predicted_prompt_job),'sha256':sha(predicted_prompt_job)},
        routing_evidence={'path':str(routing_evidence),'sha256':sha(routing_evidence)},
        selected_policy=winner,global_asr=plan['runtime'][plan['global_model']],
        prompt_asr=plan['runtime'][plan['prompt_model']],routes=plan['routes'],metrics=scores,
        selection_rule='Strictly lower DEV speaker-then-label macro normalized WER than generic; generic wins ties, then prompting before routing.',
        paired_selected_vs_generic=compare(chosen,generic,resamples=1000,seed=42),
        private_output=str(private),unknown_fallback='global generic ASR',
        english_conditioning_validated=False,
        english_requirement='If selected policy is conditional, execute that exact policy on CoVoST DEV50 before English selection; existing generic English scores do not validate it.',
        limitation='Adaptive selection and calibration reuse DEV speakers; test accuracy and open-set guarantees unmeasured. This freeze is Portuguese ASR only, not the English pipeline selection schema.')
    write_json(output,result);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('prepare');p.add_argument('--manifest',required=True);p.add_argument('--evidence',nargs='+',required=True)
    p.add_argument('--native-plan',required=True);p.add_argument('--output',required=True);p.add_argument('--prompt-file',required=True)
    p=sub.add_parser('bind-detector')
    for name in ('plan-file','selection-file','detector-report','canonical-manifest','training-manifest','output'):p.add_argument('--'+name,required=True)
    p=sub.add_parser('map')
    for name in ('binding-file','output','evidence-output'):p.add_argument('--'+name,required=True)
    p.add_argument('--allocated-model',action='store_true')
    p=sub.add_parser('prompt')
    for name in ('plan-file','map-evidence','condition','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--allocated-model',action='store_true')
    p=sub.add_parser('replay')
    for name in ('plan-file','map-evidence','output'):p.add_argument('--'+name,required=True)
    p=sub.add_parser('freeze')
    for name in ('plan-file','map-evidence','predicted-prompt-job','routing-evidence','output'):p.add_argument('--'+name,required=True)
    args=vars(parser.parse_args());action=args.pop('action')
    {'prepare':prepare,'bind-detector':detector_binding,'map':map_predictions,'prompt':run_prompt,'replay':routing_replay,'freeze':freeze_policy}[action](**args)


if __name__=='__main__':main()
