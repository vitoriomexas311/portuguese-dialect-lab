"""Experimental guarded generic ASR batch adapter, isolated from D37 source identity."""
from __future__ import annotations
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import numpy as np
from . import features
from .io import digest,revision,utcnow,write_json
from .mlx_features import MODEL_ID,PIN,WEIGHT_SHA,settings,_runtime,validate_pin

ALLOWED={'id','path','duration','start','end'}


def canonical_waveform(record):
    import soundfile as sf
    with sf.SoundFile(record['path']) as stream:
        start=float(record.get('start',0));end=float(record.get('end',len(stream)/stream.samplerate))
        if min(end,len(stream)/stream.samplerate)-start>30+1/stream.samplerate:
            raise ValueError('Actual ASR segment exceeds30seconds; explicit chunking required')
    original=features.MAX_SECONDS
    try:
        features.MAX_SECONDS=30
        return features._audio(record)
    finally:features.MAX_SECONDS=original


def identity(revisions=None):
    validate_pin(revisions)
    venv,model_dir,audit_path=settings()
    audit=json.loads(audit_path.read_text())
    weights=[r for r in audit.get('files',[]) if r['name']=='model.safetensors']
    if (audit.get('status')!='staged_verified' or audit.get('model_id')!=MODEL_ID or audit.get('revision')!=PIN
        or len(weights)!=1 or weights[0]['sha256']!=WEIGHT_SHA or not weights[0]['lfs_sha_verified']):
        raise features.FeatureUnavailable('Qwen ASR requires verified pinned official weight staging')
    for item in audit['files']:
        path=model_dir/item['name']
        if not path.is_file() or path.stat().st_size!=item['bytes']:
            raise features.FeatureUnavailable('Qwen ASR asset absent/size changed: '+item['name'])
    runtime=_runtime(venv)
    sources={name:features._digest(Path(__file__).with_name(name)) for name in
             ('qwen_asr.py','mlx_asr_runtime.py','mlx_runtime.py','mlx_features.py')}
    return dict(backend='mlx-qwen3-asr',model_id=MODEL_ID,model_revision=PIN,weight_sha256=WEIGHT_SHA,
        model_files_digest=digest(audit['files']),device='mlx-metal',dtype='float16',
        source_tree_sha256=runtime['source_tree_sha256'],runtime=runtime,
        wrapper_sources_sha256=sources,implementation_sha256=digest(sources),
        waveform_preprocessing_sha256=features._digest(Path(features.__file__)),waveform_versions=features._versions(),
        task='transcribe',language='Portuguese',context='',max_new_tokens=256,max_audio_seconds=30,
        return_timestamps=False,return_chunks=True,translation_supported=False,
        source_revision_kind='released wheel/source SHA256; not a Git source_revision')


def _execute(job_path,venv,timeout):
    if not 0<timeout<=2700:raise ValueError('ASR batch cap must be positive and <=2700seconds')
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    worker=Path(__file__).with_name('mlx_asr_runtime.py')
    started=time.monotonic();peak=0;reason=None
    with Path(job_path).with_suffix('.log').open('w') as log:
        process=subprocess.Popen([str(venv/'bin/python'),str(worker),'--job',str(job_path)],env=env,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while process.poll() is None:
                rss=subprocess.run(['ps','-o','rss=','-p',str(process.pid)],capture_output=True,text=True,check=False).stdout.strip()
                if rss:peak=max(peak,int(rss)*1024)
                if peak>10*1024**3:reason='sampled_memory_limit'
                elif time.monotonic()-started>timeout:reason='wall_time_limit'
                if reason:
                    os.killpg(process.pid,signal.SIGKILL);break
                time.sleep(.25)
            code=process.wait()
        finally:
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGKILL);process.wait()
    return dict(exit_code=code,reason=reason,sampled_peak_rss_bytes=peak,timeout_seconds=timeout,
        elapsed_seconds=time.monotonic()-started,memory_limit_bytes=10*1024**3,sampling_interval_seconds=.25)


def transcribe_batch(records,directory,*,timeout=2700,revisions=None):
    """Private outputs only. Accept no labels/references/dialect prompts."""
    if any(set(record)-ALLOWED for record in records):raise ValueError('ASR adapter forbids labels/reference/descriptive fields')
    ids=[record['id'] for record in records]
    if not ids or len(ids)!=len(set(ids)):raise ValueError('ASR needs unique nonempty record IDs')
    if any(not np.isfinite(r['duration']) or not 0<float(r['duration'])<=30 for r in records):
        raise ValueError('ASR batch inputs must have known duration in(0,30]seconds; no silent truncation')
    ident=identity(revisions);venv,model_dir,audit_path=settings()
    audit=json.loads(audit_path.read_text());directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    public_identity=dict(identity=ident,code_commit=revision(),started_at=utcnow())
    write_json(directory/'identity.json',public_identity)
    paths=[]
    for record in records:
        key=digest(dict(identity=ident,audio_sha256=features._digest(Path(record['path'])),
            start=record.get('start',0),end=record.get('end'),id=record['id']))
        paths.append(directory/(key+'.json'))
    missing=[i for i,path in enumerate(paths) if not path.exists()]
    started=time.monotonic();guard=None;progress={};error=None
    if missing:
        with tempfile.TemporaryDirectory(prefix='asr-waveforms-',dir=directory) as temporary:
            temporary=Path(temporary);job_records=[]
            for index in missing:
                waveform=canonical_waveform(records[index])
                wave=temporary/(str(index)+'.npy');np.save(wave,waveform.astype(np.float32),allow_pickle=False)
                job_records.append(dict(id=ids[index],waveform=str(wave),output=str(paths[index])))
            progress_path=directory/'progress.json'
            job=dict(model_dir=str(model_dir),model_files=audit['files'],runtime=ident['runtime'],
                     records=job_records,result=str(progress_path))
            job_path=directory/'job.json';write_json(job_path,job)
            guard=_execute(job_path,venv,timeout)
            progress=json.loads(progress_path.read_text()) if progress_path.exists() else {}
            if guard['exit_code']!=0 or progress.get('status')!='completed':
                error='Isolated Qwen ASR failed: '+str(guard)
    predictions=[]
    for record,path in zip(records,paths):
        if not path.exists():continue
        row=json.loads(path.read_text())
        if row.get('id')!=record['id'] or not isinstance(row.get('text'),str):raise ValueError('Cached ASR prediction alignment/type mismatch')
        predictions.append(row)
    if len(predictions)!=len(records):error=error or 'Incomplete Qwen ASR prediction batch'
    result=dict(status='completed' if error is None else ('timed_out' if guard and guard['reason']=='wall_time_limit' else 'failed'),
        identity=ident,code_commit=revision(),requested_ids=ids,predictions=predictions,
        requested_clips=len(records),completed_clips=len(predictions),cached_clips=len(records)-len(missing),
        computed_clips=len(predictions)-(len(records)-len(missing)),worker_guard=guard,worker_progress=progress,
        wall_seconds=time.monotonic()-started,error=error,finished_at=utcnow())
    write_json(directory/'result.json',result)
    return result
