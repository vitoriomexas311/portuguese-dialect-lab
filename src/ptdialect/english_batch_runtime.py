"""Reference-blind batched speech/MT execution with selected-runtime identity checks."""
from __future__ import annotations

import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import time

from . import cpp_runtime, nemo_runtime, qwen_asr, selected_runtime
from .downstream import TRANSLATION_MODELS, TranslationAdapter
from .io import digest
from .native_adapters import create_native_adapter
from .pipeline_policy import _candidate
from .native_quality_queue import sha


def verify_mlx_environment(identity):
    """Verify the live isolated wheel tree using stdlib only, before opening test refs."""
    expected=identity['environment_identity']
    python=Path(expected['environment'])/'bin/python'
    worker=Path(__file__).with_name('mlx_mt_worker.py').resolve()
    code=("import importlib.util,json,sys;"
          "s=importlib.util.spec_from_file_location('mt_pin_guard',sys.argv[1]);"
          "m=importlib.util.module_from_spec(s);s.loader.exec_module(m);"
          "m.validate_environment(json.loads(sys.stdin.read()));print('environment_verified')")
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONNOUSERSITE='1')
    result=subprocess.run([str(python),'-I','-c',code,str(worker)],input=json.dumps(expected),
                          text=True,capture_output=True,check=True,timeout=60,env=env)
    if result.stdout.strip()!='environment_verified':raise ValueError('Selected live MLX MT environment was not verified')


def canonical_recipe(value):
    if not isinstance(value,dict) or value.get('prompt') is not None:
        raise ValueError('English evaluation requires a generic, prompt-NONE recipe')
    conditioning=value.get('dialect_conditioning',{})
    if not isinstance(conditioning,dict):raise ValueError('Conditioning declaration must be an object')
    if conditioning.get('validated') or conditioning.get('routes') or conditioning.get('prompts'):
        raise ValueError('This English protocol cannot silently enable dialect routing/conditioning')
    speech=dict(_candidate(value.get('global_asr'),'transcribe'),task='transcribe')
    if speech.get('device') != ('mlx-metal' if speech['backend']==selected_runtime.ASR_BACKEND else 'metal'):
        raise ValueError('Only the explicitly selected Metal runtime is supported')
    english=dict(value.get('english',{}));kind=english.get('type')
    allowed={'text_mt':{'type','name','model_id','revision'},'mlx_text_mt':{'type','model_id','pins'},'direct_speech':{'type','candidate'}}
    if kind not in allowed or set(english)-allowed[kind]:raise ValueError('Unknown/unbound English mechanism fields')
    if kind=='text_mt':
        pin=english.get('revision')
        if (english.get('name')!='opusmt' or english.get('model_id')!=TRANSLATION_MODELS['opusmt']
                or not isinstance(pin,str) or len(pin)!=40 or any(x not in '0123456789abcdef' for x in pin)):
            raise ValueError('OPUS English translation requires its immutable checkpoint revision')
    elif kind=='mlx_text_mt':
        selected_runtime.validate_typed_pins(english.get('pins'),kind='mt')
        if english.get('model_id')!=selected_runtime.MT_MODEL or english['pins']['model_id']!=selected_runtime.MT_MODEL:
            raise ValueError('Unexpected selected instruction-MT model')
    elif kind=='direct_speech':
        english['candidate']=dict(_candidate(english.get('candidate'),'translate'),task='translate')
        if english['candidate'].get('backend')!='whisper.cpp' or english['candidate'].get('device')!='metal':
            raise ValueError('Direct English speech translation requires selected non-turbo native Whisper Metal')
    else:raise ValueError('Unsupported English mechanism')
    return {'global_asr':speech,'english':english,'prompt':None,'dialect_conditioning':{'validated':False}}


def native_snapshot(identity,candidate):
    runtime=identity['runtime']
    if runtime.get('source_tracked_changes'):
        raise ValueError('Selected native runtime has tracked source changes')
    return {'kind':'native','candidate':candidate,
            'model':{k:v for k,v in identity['model'].items() if k!='path'},
            'runtime':{k:v for k,v in runtime.items() if k not in {'binary','gpu_runtime_status'}},
            'adapter_sources':{name:sha(Path(__file__).with_name(name)) for name in
                               ('native_adapters.py','selected_runtime.py','cpp_runtime.py','nemo_runtime.py')}}


def speech_snapshot(candidate):
    adapter=selected_runtime.create_speech_adapter(candidate)
    try:
        if candidate['backend']==selected_runtime.ASR_BACKEND:
            # Validate actual staged file content as well as the typed metadata identity.
            _,model_dir,audit_path=qwen_asr.settings()
            import json
            for item in json.loads(audit_path.read_text())['files']:
                if sha(model_dir/item['name'])!=item['sha256']:
                    raise ValueError('Selected Qwen speech asset checksum changed')
            return {'kind':'mlx-qwen3-asr','candidate':candidate,'identity':adapter.runtime_identity}
        return native_snapshot(adapter.identity,candidate)
    finally:adapter.close()


def english_snapshot(spec):
    if spec['type']=='direct_speech':return speech_snapshot(spec['candidate'])
    if spec['type']=='mlx_text_mt':
        adapter=selected_runtime.create_selected_mt(spec)
        try:
            identity={k:v for k,v in adapter.identity.items() if k not in {'validation_seconds','load_seconds'}}
            verify_mlx_environment(identity)
            return {'kind':'mlx_text_mt','spec':spec,'identity':identity,'pins':selected_runtime.mt_pins(adapter.identity),
                    'live_environment_guard':'all pinned distribution RECORD contents verified with stdlib before neural load'}
        finally:adapter.close()
    return {'kind':'text_mt','spec':spec,'source_sha256':sha(Path(__file__).with_name('downstream.py')),
            'decode':{'num_beams':4,'do_sample':False,'max_new_tokens':256,'maximum_source_tokens':512},
            'packages':{name:importlib.metadata.version(name) for name in ('transformers','torch','numpy','tokenizers','sentencepiece')}}


def snapshots(recipe):
    return {'asr':speech_snapshot(recipe['global_asr']),'english':english_snapshot(recipe['english'])}


def _native_check(result,candidate,expected):
    if (result.get('status')!='completed' or result.get('process_exit_code')!=0
            or result.get('metal_acceleration_claim') is not True or result.get('device_requested')!='metal'):
        raise RuntimeError('Native batch lacks complete actual Metal execution')
    identity={'model':result['model'],'runtime':result['runtime']}
    if native_snapshot(identity,candidate)!=expected:
        raise ValueError('Actual native checkpoint/runtime differs from its frozen snapshot')


def speech_batch(records,candidate,expected,directory):
    """Only paths or the strict audio-record whitelist cross a speech adapter."""
    directory=Path(directory)
    if any(r.get('start',0)!=0 or r.get('end') is not None for r in records):
        raise ValueError('Whole-file batched speech cannot silently ignore a reference segment')
    if candidate['backend']==selected_runtime.ASR_BACKEND:
        clean=[{key:r[key] for key in ('id','path','duration')} for r in records]
        result=qwen_asr.transcribe_batch(clean,directory,timeout=2700,
                    revisions={expected['identity']['model_id']:expected['identity']['model_revision']})
        guard=result.get('worker_guard') or {};progress=result.get('worker_progress') or {}
        if (result.get('status')!='completed' or result.get('identity')!=expected['identity']
                or result.get('cached_clips')!=0 or result.get('completed_clips')!=len(records)
                or guard.get('exit_code')!=0 or guard.get('reason') is not None
                or progress.get('status')!='completed' or progress.get('metal_peak_allocated_bytes',0)<=0):
            raise RuntimeError('Qwen batch lacks complete pinned actual-Metal evidence')
        predictions=result.get('predictions',[])
        if [r.get('id') for r in predictions]!=[r['id'] for r in records]:
            raise ValueError('Qwen batch prediction IDs/order differ from all requested audio')
        metadata={k:v for k,v in result.items() if k not in {'predictions','requested_ids','worker_progress'}}
        metadata['actual_metal_peak_allocated_bytes']=progress['metal_peak_allocated_bytes']
        texts=[r.get('text') for r in predictions]
        metadata['termination_counts']={reason:sum(str(p.get('finish_reason'))==reason for p in predictions)
                                       for reason in sorted({str(p.get('finish_reason')) for p in predictions})}
        metadata['truncated_count']=sum(bool(p.get('truncated')) for p in predictions)
    else:
        paths=[r['path'] for r in records]
        if candidate['backend']=='nemo':result=nemo_runtime.transcribe_batch(paths,directory,device='metal',timeout_seconds=3600)
        else:result=cpp_runtime.transcribe_batch(paths,directory,model_name=candidate['model'],device='metal',
                    task=candidate.get('task','transcribe'),beam_size=candidate.get('beam_size',5),threads=4,timeout_seconds=3600)
        _native_check(result,candidate,expected)
        predictions=result.get('predictions',[])
        if len(predictions)!=len(records):raise ValueError('Native batch omitted audio predictions')
        if any(p.get('audio_sha256')!=r['audio_sha256'] for p,r in zip(predictions,records)):
            raise ValueError('Native batch audio checksum/order differs')
        texts=[r.get('text') for r in predictions]
        metadata={k:v for k,v in result.items() if k not in {'predictions','files'}}
    if len(texts)!=len(records) or any(not isinstance(t,str) for t in texts):
        raise ValueError('Incomplete/non-string speech outputs cannot produce whole-cohort quality')
    metadata['empty_hypotheses']=sum(not t.strip() for t in texts)
    return texts,metadata


def english_batch(records,texts,spec,expected,directory):
    """ASR has exited before this function; text-MT receives only machine strings."""
    if len(texts)!=len(records) or any(not isinstance(t,str) for t in texts):
        raise ValueError('Require all machine ASR strings before translation')
    if spec['type']=='direct_speech':return speech_batch(records,spec['candidate'],expected,directory)
    if spec['type']=='text_mt':
        if english_snapshot(spec)!=expected:raise ValueError('Frozen OPUS runtime/source/packages changed')
        adapter=TranslationAdapter('opusmt',device='cpu',revision=spec['revision'])
        try:
            if adapter.identity!={'model_id':spec['model_id'],'revision':spec['revision']}:
                raise ValueError('Actual OPUS model differs from its immutable selection')
            started=time.monotonic();values=[adapter.translate(text) for text in texts]
            metadata={'identity':adapter.identity,'load_seconds':adapter.load_seconds,
                      'inference_seconds':time.monotonic()-started,'model_loads':1,'strings':len(values),
                      'token_cap_observability':'Text-only OPUS adapter does not expose per-output stopping reason; bounded strings are retained'}
        finally:adapter.close()
    else:
        adapter=selected_runtime.create_selected_mt(spec);values=[];batches=[]
        try:
            stable={k:v for k,v in adapter.identity.items() if k not in {'validation_seconds','load_seconds'}}
            if stable!=expected['identity'] or selected_runtime.mt_pins(adapter.identity)!=expected['pins']:
                raise ValueError('Frozen selected instruction-MT full identity changed')
            for offset in range(0,len(texts),50):
                batch=adapter.translate_batch(texts[offset:offset+50]);part=batch['translations'];meta=batch['metadata']
                count=min(50,len(texts)-offset);worker=meta.get('worker',{})
                if (len(part)!=count or any(not isinstance(t,str) for t in part)
                        or worker.get('status')!='completed' or worker.get('completed')!=count or worker.get('expected')!=count):
                    raise ValueError('Incomplete selected MT batch; no partial whole-cohort quality')
                values.extend(part);batches.append(meta)
            metadata={'identity':stable,'fixed_batch_size':50,'worker_batches':len(batches),
                      'model_loads':sum(bool(b['worker'].get('model_loaded')) for b in batches),
                      'batches':batches,'strings':len(values),
                      'reached_token_cap_count':sum(b['worker'].get('reached_token_cap_count',0) for b in batches),
                      'empty_generated_count':sum(b['worker'].get('empty_generated_count',0) for b in batches)}
        finally:adapter.close()
    if len(values)!=len(records) or any(not isinstance(t,str) for t in values):
        raise ValueError('Translation count/type mismatch; no partial whole-cohort quality')
    metadata['empty_hypotheses']=sum(not t.strip() for t in values)
    return values,metadata
