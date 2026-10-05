"""Standalone isolated MLX feature worker; import no ML runtime in describe mode."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''): value.update(chunk)
    return value.hexdigest()


def describe():
    from importlib.metadata import distribution,distributions
    import platform
    import sys
    dist=distribution('mlx-qwen3-asr')
    files=[]
    for entry in sorted(dist.files,key=str):
        name=str(entry)
        if name.startswith('mlx_qwen3_asr/') and '__pycache__' not in name or 'licenses/LICENSE' in name:
            path=Path(dist.locate_file(entry))
            files.append(dict(path=name,sha256=sha(path),bytes=path.stat().st_size))
    source_hash=hashlib.sha256(json.dumps(files,sort_keys=True,default=str).encode()).hexdigest()
    return dict(source_tree_sha256=source_hash,source_files=files,
                versions={d.metadata['Name']:d.version for d in sorted(distributions(),key=lambda d:d.metadata['Name'].lower())},
                python=sys.version,platform=platform.platform())


def atomic(path,data):
    path=Path(path); temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,sort_keys=True,allow_nan=False));temporary.replace(path)


def pool_valid(states, length, np):
    """Pool only genuine encoder tokens; padding must never enter statistics."""
    states=np.asarray(states,dtype=np.float32)
    if states.ndim!=2 or states.shape[1]!=1024 or not 0<int(length)<=len(states):
        raise ValueError('Invalid encoder states/valid output length')
    valid=states[:int(length)]
    if not np.isfinite(valid).all():raise ValueError('Nonfinite encoder states')
    return np.concatenate([valid.mean(axis=0),valid.std(axis=0)]).astype(np.float32)


def work(job_path):
    import gc
    import numpy as np
    job=json.loads(Path(job_path).read_text())
    allowed={'id','waveform','output'}
    if any(set(row)!=allowed for row in job['records']):
        raise ValueError('Worker accepts sanitized ID/waveform/output only')
    if describe()!=job['runtime']:
        raise ValueError('Runtime/package identity changed before model load')
    # No repository-ID resolution: only the audited pinned local directory.
    model_path=Path(job['model_dir'])
    for item in job['model_files']:
        path=model_path/item['name']
        if path.stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:
            raise ValueError('Local checkpoint changed: '+item['name'])
    import mlx.core as mx
    from mlx_qwen3_asr import load_model
    from mlx_qwen3_asr.audio import compute_features
    mx.set_default_device(mx.gpu)
    report=dict(status='loading',completed=[],model_load_seconds=None,inference_seconds=0.,processed_audio_seconds=0.)
    atomic(job['result'],report)
    load_started=time.monotonic()
    model,_=load_model(str(model_path),dtype=mx.float16)
    tower=model.audio_tower
    del model
    gc.collect()
    mx.eval(tower.parameters());mx.synchronize()
    if mx.get_peak_memory()>10*1024**3:raise MemoryError('Metal allocator peak exceeds10GiB')
    report.update(status='extracting',model_load_seconds=time.monotonic()-load_started)
    atomic(job['result'],report)
    for record in job['records']:
        waveform=np.load(record['waveform'],allow_pickle=False)
        if waveform.dtype!=np.float32 or waveform.ndim!=1 or not 400<=len(waveform)<=160000 or not np.isfinite(waveform).all():
            raise ValueError('Worker requires finite mono float32 canonical16kHz audio <=10s')
        started=time.monotonic()
        mel,lens=compute_features(waveform,sr=16000,padding='do_not_pad')
        # Match the audited package's transcription encoder path: frontend
        # computes float32, then inputs use the loaded tower's float16 dtype.
        states,valid=tower(mel.astype(mx.float16),lens)
        mx.eval(states,valid);mx.synchronize()
        if mx.get_peak_memory()>10*1024**3:raise MemoryError('Metal allocator peak exceeds10GiB')
        row=pool_valid(np.asarray(states[0]),int(valid[0].item()),np)
        elapsed=time.monotonic()-started
        destination=Path(record['output']);temporary=destination.with_suffix('.tmp.npy')
        np.save(temporary,row,allow_pickle=False);temporary.replace(destination)
        report['completed'].append(dict(id=record['id'],output=str(destination),valid_tokens=int(valid[0].item()),audio_seconds=len(waveform)/16000,inference_seconds=elapsed))
        report['inference_seconds']+=elapsed;report['processed_audio_seconds']+=len(waveform)/16000
        report['metal_peak_allocated_bytes']=int(mx.get_peak_memory())
        atomic(job['result'],report)
    report['status']='completed';atomic(job['result'],report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--describe',action='store_true');parser.add_argument('--job')
    args=parser.parse_args()
    if args.describe:print(json.dumps(describe(),sort_keys=True))
    elif args.job:work(args.job)
    else:parser.error('--describe or --job required')


if __name__=='__main__':main()
