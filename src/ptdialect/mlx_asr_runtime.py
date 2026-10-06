"""Standalone generic Portuguese Qwen MLX ASR worker; no translation/dialect API."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
if __package__:
    from .mlx_runtime import describe,sha,atomic
else:
    from mlx_runtime import describe,sha,atomic


def transcribe_independent(session,waveform):
    """Persistent weights/tokenizer, fresh transcription call and empty context."""
    return session.transcribe((waveform,16000),language='Portuguese',context='',
        return_timestamps=False,return_chunks=True,diarize=False,max_new_tokens=256,verbose=False)


def work(job_path):
    import numpy as np
    job=json.loads(Path(job_path).read_text())
    if any(set(row)!={'id','waveform','output'} for row in job['records']):
        raise ValueError('ASR worker only accepts sanitized IDs/waveforms/outputs')
    if describe()!=job['runtime']:
        raise ValueError('Runtime/source identity changed before ASR model load')
    model_path=Path(job['model_dir'])
    for item in job['model_files']:
        path=model_path/item['name']
        if path.stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:
            raise ValueError('Pinned ASR checkpoint file changed: '+item['name'])
    import mlx.core as mx
    from mlx_qwen3_asr import Session
    mx.set_default_device(mx.gpu)
    report=dict(status='loading',completed=[],model_load_seconds=None,inference_seconds=0.,processed_audio_seconds=0.)
    atomic(job['result'],report)
    started=time.monotonic()
    session=Session(model=str(model_path),tokenizer_model=str(model_path),dtype=mx.float16)
    mx.synchronize()
    if mx.get_peak_memory()>10*1024**3:raise MemoryError('ASR Metal allocator peak exceeds10GiB')
    report.update(status='transcribing',model_load_seconds=time.monotonic()-started)
    atomic(job['result'],report)
    for record in job['records']:
        waveform=np.load(record['waveform'],allow_pickle=False)
        if waveform.ndim!=1 or waveform.dtype!=np.float32 or not 400<=len(waveform)<=480000 or not np.isfinite(waveform).all():
            raise ValueError('ASR requires finite canonical mono float32 16kHz audio <=30s')
        started=time.monotonic()
        result=transcribe_independent(session,waveform)
        mx.synchronize()
        elapsed=time.monotonic()-started
        if mx.get_peak_memory()>10*1024**3:raise MemoryError('ASR Metal allocator peak exceeds10GiB')
        if not isinstance(result.text,str):raise ValueError('Native ASR text must be a string')
        prediction=dict(id=record['id'],text=result.text,language=result.language,
            finish_reason=result.finish_reason,truncated=result.truncated,chunks=result.chunks,
            audio_seconds=len(waveform)/16000,inference_seconds=elapsed,
            metal_peak_allocated_bytes=int(mx.get_peak_memory()))
        atomic(record['output'],prediction)
        report['completed'].append(dict(id=record['id'],output=record['output']))
        report['inference_seconds']+=elapsed;report['processed_audio_seconds']+=len(waveform)/16000
        report['metal_peak_allocated_bytes']=int(mx.get_peak_memory())
        atomic(job['result'],report)
    report['status']='completed';atomic(job['result'],report)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',required=True)
    work(parser.parse_args().job)


if __name__=='__main__':main()
