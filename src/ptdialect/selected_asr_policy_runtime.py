"""Execute an actual DEV-frozen ASR policy on reference-blind <=10s audio.

Separate from frozen speech backends: this is the missing policy-level batching
layer, including global fallback for abstentions and real conditional decoding.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
import time

import numpy as np

from . import asr_conditioning_controller as controller, english_batch_runtime as batch
from .io import digest, read_committed_json, write_json
from .native_quality_queue import sha

SOURCES=('selected_asr_policy_runtime.py','asr_conditioning_controller.py','english_batch_runtime.py',
         'features.py','feature_dispatch.py','extended_features.py','mlx_features.py','model_variants.py',
         'four_encoder.py','inference.py','calibration.py','selected_runtime.py','native_adapters.py',
         'cpp_runtime.py','nemo_runtime.py','qwen_asr.py')


def sources():return {name:sha(Path(__file__).with_name(name)) for name in SOURCES}


def resolve(policy_file):
    """Metadata/files only. Never loads joblib, waveform, neural model or test refs."""
    policy=read_committed_json(policy_file)
    if (policy.get('schema')!='portuguese-asr-dev-policy-freeze-v1' or policy.get('frozen') is not True
            or policy.get('split')!='dev' or policy.get('source_pins')!=controller.source_pins()):
        raise ValueError('Require actual committed unchanged DEV ASR policy freeze')
    plan=controller.verify_bound(policy['plan'])
    if controller.validate_plan(policy['plan']['path'])!=plan:raise ValueError('ASR policy plan drift')
    kinds=('generic','predicted_prompt','predicted_route')
    if set(policy.get('metrics',{}))!=set(kinds):raise ValueError('Require all three deployable DEV policy comparisons')
    for metric in policy['metrics'].values():
        if (metric.get('status')!='measured' or metric.get('clips')!=plan['cohort']['clips']
                or not np.isfinite(metric.get(controller.METRIC,np.nan))):
            raise ValueError('Policy requires real complete matched DEV ASR metrics')
    winner=min(kinds,key=lambda k:(policy['metrics'][k][controller.METRIC],kinds.index(k)))
    if policy.get('selected_policy')!=winner:raise ValueError('Policy differs from predeclared DEV-only winner')
    if policy.get('global_asr')!=plan['runtime'][plan['global_model']] or policy.get('prompt_asr')!=plan['runtime'][plan['prompt_model']]:
        raise ValueError('ASR policy changed its measured global/prompt runtime')
    if policy.get('routes')!=plan['routes']:raise ValueError('ASR routes differ from committed DEV choice')
    prompt=controller.verify_bound(policy['prompt_job']);routing=controller.verify_bound(policy['routing_evidence'])
    if prompt.get('condition')!='predicted' or prompt.get('plan')!=policy['plan'] or routing.get('plan')!=policy['plan']:
        raise ValueError('Policy requires matching actual predicted-only DEV evidence')
    controller.checked_map(plan,policy['detector_map']['path'])
    mapping=controller.verify_bound(policy['detector_map']);binding=controller.verify_bound(mapping['binding'])
    controller.verify_bound(binding['selection']);controller.verify_bound(binding['detection_test_evidence'])
    if sha(binding['detector_artifact'])!=binding['detector_artifact_sha256']:
        raise ValueError('Frozen selected detector artifact changed')
    for name in ('canonical_manifest','training_manifest'):
        if sha(binding[name])!=binding[name+'_sha256']:raise ValueError('Detector training/calibration manifest changed')
    models={plan['global_model']}
    if winner=='predicted_prompt':models.add(plan['prompt_model'])
    elif winner=='predicted_route':models.update(plan['routes'].values())
    for model in sorted(models):
        if batch.speech_snapshot(plan['runtime'][model]['candidate'])!=plan['runtime'][model]['snapshot']:
            raise ValueError('Selected actual speech runtime changed: '+model)
    return dict(policy=policy,plan=plan,detector_binding=binding,policy_file=str(policy_file),
                policy_sha256=sha(policy_file),sources=sources(),models=sorted(models))


def snapshot(policy_file):
    value=resolve(policy_file)
    return dict(policy_file=str(policy_file),policy_sha256=value['policy_sha256'],sources=value['sources'],
        selected_policy=value['policy']['selected_policy'],plan_sha256=value['policy']['plan']['sha256'],
        detector_artifact_sha256=value['detector_binding']['detector_artifact_sha256'],
        calibration_identity=value['detector_binding']['calibration_identity'],
        runtimes={model:value['plan']['runtime'][model] for model in value['models']})


def clean_audio(records):
    allowed={'id','path','duration','audio_sha256','start','end'}
    if not records or len({r['id'] for r in records})!=len(records):raise ValueError('Require unique nonempty audio IDs')
    clean=[]
    for record in records:
        if (not np.isfinite(record['duration']) or not 3<=record['duration']<=10
                or record.get('start',0)!=0 or record.get('end') is not None):
            raise ValueError('Selected policy study requires whole3–10s files; no truncation or ignored segments')
        clean.append({k:v for k,v in record.items() if k in allowed})
    return clean


def detector_decisions(records,context,directory):
    """Actual encoder/head inference only after allocation, with no reference fields."""
    from . import features
    from .extended_features import build_features
    from .inference import load_detector,_pinning,_probabilities,_threshold,waveform_rms,SILENCE_RMS_THRESHOLD
    from .model_variants import helper_sha256,scoped_feature_models
    binding=context['detector_binding'];artifact,actual=load_detector(binding['detector_artifact'])
    if actual!=binding['detector_artifact_sha256'] or artifact.get('calibration_identity')!=binding['calibration_identity']:
        raise ValueError('Actual detector/calibration differs from its frozen binding')
    feature=artifact['feature'];pins,_,warnings=_pinning(artifact,feature,False)
    if warnings or feature in {'text_char','text_word','acoustic_text','phone_ngram'}:
        raise ValueError('Unsupported/unpinned provisional text/phone detector; never substitute reference transcripts')
    if artifact.get('feature_override_helper_sha256') not in (None,helper_sha256()):raise ValueError('Frozen feature override helper changed')
    if feature=='multi_encoder_qwen':
        from .extended_features import routing_provenance,runtime_provenance,validate_components
        if (artifact.get('feature_routing')!=routing_provenance(feature)
                or validate_components(artifact.get('feature_identities',[]))!=validate_components(runtime_provenance(10,pins))):
            raise ValueError('Frozen detector component provenance drift')
    elif feature=='qwen_encoder':
        from .mlx_features import identity
        current=identity(10,pins)
        if artifact.get('feature_versions')!=current['versions'] or artifact.get('feature_implementation_sha256')!=current['implementation_sha256']:
            raise ValueError('Frozen Qwen detector runtime/source drift')
    elif artifact.get('feature_versions')!=features._versions() or artifact.get('feature_implementation_sha256')!=sha(features.__file__):
        raise ValueError('Frozen acoustic/SSL detector runtime/source drift')
    clean=[{k:v for k,v in r.items() if k in {'id','path','duration','start','end'}} for r in records]
    old_pins=features.MODEL_REVISIONS;old_duration=features.MAX_SECONDS
    try:
        features.MODEL_REVISIONS=dict(pins);features.MAX_SECONDS=10
        with scoped_feature_models(artifact.get('feature_model_overrides',{}),10):
            audible=[waveform_rms(features._audio(r))>SILENCE_RMS_THRESHOLD for r in clean]
            matrix,ids=build_features(clean,feature,'.artifacts/features')
    finally:features.MODEL_REVISIONS=old_pins;features.MAX_SECONDS=old_duration
    if ids!=[r['id'] for r in clean] or (artifact.get('feature_width') is not None and matrix.shape[1]!=artifact['feature_width']):
        raise ValueError('Selected detector feature count/order/width changed')
    threshold,threshold_status=_threshold(artifact,None);decisions={};private=[]
    for record,vector,signal in zip(clean,matrix,audible):
        p,calibration=_probabilities(artifact,np.asarray([vector]));confidence=float(p.max())
        label=artifact['labels'][int(p.argmax())] if signal and confidence>=threshold else None
        decisions[record['id']]=label;private.append(dict(id=record['id'],label=label,confidence=confidence))
    write_json(Path(directory)/'detector-decisions.json',private)
    metadata=dict(detector_artifact_sha256=actual,feature=feature,clips=len(clean),threshold=threshold,
        threshold_status=threshold_status,calibration=calibration,calibration_identity=binding['calibration_identity'],
        abstentions=sum(v is None for v in decisions.values()),map_digest=digest(decisions),
        numerical_silence_clips=sum(not value for value in audible),open_set_guarantee=False)
    del artifact,matrix;gc.collect()  # Release the head/features before speech model loading.
    return decisions,metadata


def groups_for(records,context,decisions):
    plan=context['plan'];kind=context['policy']['selected_policy'];groups={}
    prompts=controller.verify_bound(plan['prompts'])
    if set(decisions)!={r['id'] for r in records}:raise ValueError('Every audio ID needs a decision; no reference fallback')
    for record in records:
        label=decisions[record['id']];model=plan['global_model'];prompt=None
        if kind=='predicted_prompt' and label in prompts:model=plan['prompt_model'];prompt=prompts[label]
        elif kind=='predicted_route':model=plan['routes'].get(label,model)
        key=(model,prompt)
        groups.setdefault(key,[]).append(record)
    return groups


def transcribe_batch(records,policy_file,expected,directory,*,allocated_model=False):
    if not allocated_model:raise ValueError('Explicit sole-model allocation required before policy inference')
    if snapshot(policy_file)!=expected:raise ValueError('Selected policy/source/runtime differs from frozen evaluation snapshot')
    context=resolve(policy_file);clean=clean_audio(records);directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    if context['policy']['selected_policy']=='generic':
        decisions={r['id']:None for r in clean};detector={'status':'not_run_generic_policy'}
    else:decisions,detector=detector_decisions(clean,context,directory/'detector')
    groups=groups_for(clean,context,decisions);outputs={};metadata=[]
    for index,((model,prompt),group) in enumerate(groups.items()):
        runtime=context['plan']['runtime'][model];candidate=runtime['candidate'];path=directory/f'speech-{index}'
        if prompt is None:
            texts,actual=batch.speech_batch(group,candidate,runtime['snapshot'],path)
        else:
            if candidate['backend']!='whisper.cpp':raise ValueError('Selected prompt backend does not support prompting')
            from .cpp_runtime import transcribe_batch as native
            actual=native([r['path'] for r in group],path,model_name=candidate['model'],device='metal',
                task='transcribe',prompt=prompt,beam_size=candidate['beam_size'],threads=4,timeout_seconds=3600)
            batch._native_check(actual,candidate,runtime['snapshot'])
            predictions=actual.get('predictions',[])
            if len(predictions)!=len(group) or any(p.get('audio_sha256')!=r['audio_sha256'] for p,r in zip(predictions,group)):
                raise ValueError('Prompt speech predictions/audio order differ')
            texts=[r.get('text') for r in predictions]
            actual={k:v for k,v in actual.items() if k not in {'predictions','files'}}
        if len(texts)!=len(group) or any(not isinstance(t,str) for t in texts):raise ValueError('Incomplete actual selected ASR output; no partial quality')
        for record,text in zip(group,texts):outputs[record['id']]=text
        metadata.append(dict(model=model,prompt=prompt,clips=len(group),runtime=actual))
    if set(outputs)!={r['id'] for r in clean}:raise ValueError('Selected policy omitted audio')
    texts=[outputs[r['id']] for r in clean]
    return texts,dict(status='completed',policy_sha256=expected['policy_sha256'],selected_policy=context['policy']['selected_policy'],
        detector=detector,speech_groups=metadata,group_count=len(groups),clips=len(clean),empty_hypotheses=sum(not t.strip() for t in texts),
        wall_seconds=time.monotonic()-started,model_processes_serial=True,actual_conditional_decoding=context['policy']['selected_policy']!='generic',
        timing_scope='Actual grouped policy execution including detector/features/model group loads; not generic replay or streaming latency')
