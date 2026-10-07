"""Selected experimental runtimes with typed checkpoint and SHA256 identities.

No released-wheel digest is represented as a Git commit. Constructors validate
metadata/assets only; all neural work remains in the existing guarded workers.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import threading
import uuid
from .io import digest

ASR_BACKEND = 'mlx-qwen3-asr'
ASR_MODEL = 'qwen3-asr-0.6b'
MT_TYPE = 'mlx_text_mt'
MT_MODEL = 'mlx-community/Qwen3-4B-Instruct-2507-4bit'


def source_sha():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def asr_pins(identity):
    return dict(model_id=identity['model_id'], revision=identity['model_revision'],
        sha256=identity['weight_sha256'], runtime_source_tree_sha256=identity['source_tree_sha256'],
        runtime_identity_sha256=digest(identity), adapter_source_sha256=source_sha())


def mt_pins(identity):
    # Measured load/validation durations are observations, not executable identity.
    stable = {k:v for k,v in identity.items() if k not in {'load_seconds','validation_seconds'}}
    return dict(model_id=identity['model']['repository'], revision=identity['model']['revision'],
        model_files_sha256=digest(identity['model']['files']),
        runtime_identity_sha256=digest(stable), adapter_source_sha256=source_sha())


def validate_typed_pins(pins, *, kind):
    expected = ({'model_id','revision','sha256','runtime_source_tree_sha256',
                 'runtime_identity_sha256','adapter_source_sha256'} if kind=='asr' else
                {'model_id','revision','model_files_sha256','runtime_identity_sha256','adapter_source_sha256'})
    if not isinstance(pins,dict) or set(pins)!=expected:
        raise ValueError('Selected MLX runtime requires complete typed checkpoint/runtime SHA256 pins')
    for key,value in pins.items():
        if key=='model_id':continue
        length=40 if key=='revision' else 64
        if not isinstance(value,str) or len(value)!=length or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('Invalid selected MLX identity field: '+key)
    return pins


class SelectedQwenASR:
    load_seconds = None

    def __init__(self, candidate):
        from . import qwen_asr
        allowed={'backend','model','task','device','pins','timeout_seconds'}
        if (set(candidate)-allowed or candidate.get('backend')!=ASR_BACKEND
                or candidate.get('model')!=ASR_MODEL or candidate.get('task','transcribe')!='transcribe'
                or candidate.get('device')!='mlx-metal'):
            raise ValueError('Qwen selected adapter supports explicit generic Portuguese Metal ASR only')
        pins=validate_typed_pins(candidate.get('pins'),kind='asr')
        self.runtime_identity=qwen_asr.identity({pins['model_id']:pins['revision']})
        if pins!=asr_pins(self.runtime_identity):
            raise ValueError('Selected Qwen ASR checkpoint/runtime identity changed')
        self.timeout=candidate.get('timeout_seconds',300)
        if isinstance(self.timeout,bool) or not isinstance(self.timeout,int) or not 1<=self.timeout<=600:
            raise ValueError('Selected Qwen per-chunk watchdog must be 1–600 seconds')
        self.root=Path('.artifacts/selected-qwen-asr')/uuid.uuid4().hex
        self.identity={**self.runtime_identity,'selected_pins':pins,
            'context_lifetime':'one fresh guarded worker/model per at-most-30s chunk; no cross-chunk context'}
        self._lock=threading.Lock();self._closed=False;self.last_result=None;self.last_call_metadata=None

    def transcribe(self, audio, prompt=None):
        from . import qwen_asr
        from .native_adapters import _audio
        import soundfile as sf
        if prompt is not None:
            raise ValueError('Selected Qwen ASR has no validated Portuguese dialect prompt API')
        samples=_audio(audio)
        if len(samples)<400:
            raise ValueError('Qwen ASR requires at least400 samples; no silent audio padding')
        with self._lock:
            if self._closed:raise RuntimeError('Selected Qwen ASR adapter is closed')
            directory=self.root/uuid.uuid4().hex;directory.mkdir(parents=True)
            path=directory/'input.float.wav';sf.write(path,samples,16000,subtype='FLOAT')
            record=dict(id='chunk',path=str(path),duration=len(samples)/16000)
            result=qwen_asr.transcribe_batch([record],directory/'batch',timeout=self.timeout,
                revisions={self.runtime_identity['model_id']:self.runtime_identity['model_revision']})
            self.last_result=result
            guard=result.get('worker_guard') or {};progress=result.get('worker_progress') or {}
            if (result.get('status')!='completed' or result.get('identity')!=self.runtime_identity
                    or result.get('cached_clips')!=0 or result.get('completed_clips')!=1
                    or guard.get('exit_code')!=0 or guard.get('reason') is not None
                    or progress.get('status')!='completed' or progress.get('metal_peak_allocated_bytes',0)<=0):
                raise RuntimeError('Selected Qwen ASR lacks a complete pinned actual-Metal result')
            predictions=result.get('predictions',[])
            if len(predictions)!=1 or predictions[0].get('id')!='chunk' or not isinstance(predictions[0].get('text'),str):
                raise RuntimeError('Selected Qwen ASR prediction alignment/type differs')
            self.last_call_metadata=dict(worker_guard=guard,metal_peak_allocated_bytes=progress['metal_peak_allocated_bytes'],
                finish_reason=predictions[0].get('finish_reason'),truncated=predictions[0].get('truncated'),
                runtime_identity_sha256=digest(self.runtime_identity),private_evidence=str(directory))
            return predictions[0]['text']

    def close(self):
        with self._lock:self._closed=True


def create_speech_adapter(candidate):
    if candidate.get('backend')==ASR_BACKEND:return SelectedQwenASR(candidate)
    from .native_adapters import create_native_adapter
    return create_native_adapter(candidate)


def create_selected_mt(spec):
    from .mlx_mt import MLXTranslationAdapter
    if spec.get('type')!=MT_TYPE or spec.get('model_id')!=MT_MODEL:
        raise ValueError('Unsupported selected experimental text translation candidate')
    pins=validate_typed_pins(spec.get('pins'),kind='mt')
    adapter=MLXTranslationAdapter()
    if pins!=mt_pins(adapter.identity):
        adapter.close()
        raise ValueError('Selected instruction-MT checkpoint/runtime/prompt/decoder identity changed')
    return adapter
