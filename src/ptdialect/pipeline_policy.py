"""Frozen development-selected runtime policies, separate from classifier weights."""
from __future__ import annotations

import json
from pathlib import Path

from .downstream import TRANSLATION_MODELS
from .cpp_runtime import MODEL_HASHES


def _revision(value):
    return isinstance(value, str) and len(value) == 40 and all(c in '0123456789abcdef' for c in value)


def _candidate(value, task):
    if isinstance(value,dict) and value.get('backend')=='mlx-qwen3-asr':
        from .selected_runtime import ASR_MODEL, validate_typed_pins
        if value.get('model')!=ASR_MODEL or task!='transcribe' or value.get('task','transcribe')!=task or value.get('device')!='mlx-metal':
            raise ValueError('Selected Qwen supports explicit generic Portuguese Metal ASR only')
        pins=validate_typed_pins(value.get('pins'),kind='asr')
        if pins['model_id']!='Qwen/Qwen3-ASR-0.6B':
            raise ValueError('Unexpected selected Qwen ASR checkpoint')
        return value
    if not isinstance(value, dict) or value.get('backend') not in {'whisper.cpp', 'nemo'}:
        raise ValueError('Policy requires an explicit supported native candidate')
    if value.get('task', 'transcribe') != task:
        raise ValueError('Policy candidate has the wrong speech task')
    if value['backend'] == 'nemo' and (value.get('model') != 'parakeet' or task != 'transcribe'):
        raise ValueError('Parakeet supports transcription only')
    if value['backend'] == 'whisper.cpp' and value.get('model') not in MODEL_HASHES:
        raise ValueError('Unknown native Whisper model')
    if task == 'translate' and 'turbo' in value.get('model', ''):
        raise ValueError('Turbo is not trained for direct speech translation')
    pins = value.get('pins')
    if not isinstance(pins, dict) or set(pins) != {'model_id', 'revision', 'sha256', 'source_revision'}:
        raise ValueError('Frozen native candidate requires complete checkpoint and runtime pins')
    if not _revision(pins['revision']) or not _revision(pins['source_revision']):
        raise ValueError('Native checkpoint/runtime revisions must be immutable commit SHAs')
    sha = pins['sha256']
    if not isinstance(sha, str) or len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha):
        raise ValueError('Native weight SHA256 is invalid')
    return value


def load_policy(path):
    path = Path(path).resolve()
    policy = json.loads(path.read_text())
    if policy.get('schema_version') != 1 or policy.get('frozen') is not True:
        raise ValueError('Pipeline policy must be a frozen version-1 selection')
    evidence = policy.get('validation_evidence', [])
    if not isinstance(evidence, list) or not evidence:
        raise ValueError('Pipeline policy requires saved development evidence')
    verified, evidence_records = [], []
    for item in evidence:
        source = (path.parent / item).resolve()
        if not source.is_relative_to(path.parent) or source.suffix != '.json':
            raise ValueError('Policy evidence must be JSON within its result directory')
        record = json.loads(source.read_text())
        if record.get('status') != 'completed' or record.get('split', record.get('evaluation_split')) != 'dev':
            raise ValueError('Only completed development evidence can select a pipeline')
        verified.append(record.get('run_id', str(source.name)))
        evidence_records.append(record)
    _candidate(policy.get('global_asr'), 'transcribe')
    conditioning = policy.get('dialect_conditioning', {})
    if not isinstance(conditioning, dict):
        raise ValueError('Dialect conditioning policy must be an object')
    if conditioning.get('validated') is True:
        if not conditioning.get('validation_evidence'):
            raise ValueError('Conditioning requires its own development comparison evidence')
        if not set(conditioning['validation_evidence']) <= set(evidence):
            raise ValueError('Conditioning comparison evidence must be among the verified development runs')
        for label, candidate in conditioning.get('routes', {}).items():
            _candidate(candidate, 'transcribe')
        for label, prompt in conditioning.get('prompts', {}).items():
            if not isinstance(prompt, str):
                raise ValueError('Conditioning prompts must be documented strings')
            candidate = conditioning.get('routes', {}).get(label, policy['global_asr'])
            if prompt and candidate['backend'] != 'whisper.cpp':
                raise ValueError('Selected backend has no supported prompt mechanism')
    english = policy.get('english')
    if not isinstance(english, dict):
        raise ValueError('Frozen pipeline must declare its English translation mechanism')
    if english.get('type') == 'text_mt':
        name = english.get('name')
        if name not in TRANSLATION_MODELS or english.get('model_id') != TRANSLATION_MODELS[name] or not _revision(english.get('revision')):
            raise ValueError('Text translation identity is unsupported or unpinned')
    elif english.get('type') == 'mlx_text_mt':
        from .selected_runtime import MT_MODEL, validate_typed_pins
        pins=validate_typed_pins(english.get('pins'),kind='mt')
        if english.get('model_id')!=MT_MODEL or pins['model_id']!=MT_MODEL:
            raise ValueError('Unsupported selected instruction-MT checkpoint')
    elif english.get('type') == 'direct_speech':
        _candidate(english.get('candidate'), 'translate')
    else:
        raise ValueError('Unknown English translation mechanism')
    if not any(r.get('human_english_provenance_enabled') is True and
               isinstance(r.get('translation_metrics', {}).get('chrf_plus_plus'), (int, float))
               for r in evidence_records):
        raise ValueError('English pipeline selection requires measured human-reference development evidence')
    policy['_verified_development_runs'] = verified
    return policy


def select_asr(policy, label):
    candidate = policy['global_asr']
    prompt = None
    conditioning = policy.get('dialect_conditioning', {})
    used = False
    if label is not None and conditioning.get('validated') is True:
        routes, prompts = conditioning.get('routes', {}), conditioning.get('prompts', {})
        if label in routes:
            candidate = routes[label]; used = candidate != policy['global_asr']
        if prompts.get(label):
            prompt = prompts[label]; used = True
    return candidate, prompt, {'status': ('development-selected-native-policy' if candidate['backend'] in {'whisper.cpp','nemo'}
                                         else 'development-selected-runtime-policy'),
                              'conditioning_validated': used,
                              'unknown_fallback': label is None,
                              'selection_evidence': policy['_verified_development_runs']}
