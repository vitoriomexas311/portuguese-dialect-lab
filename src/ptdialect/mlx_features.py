"""Pinned Qwen frozen audio features through an isolated, offline MLX process."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import numpy as np
from .io import digest,read_jsonl,revision,utcnow,write_json
from . import features

MODEL_ID='Qwen/Qwen3-ASR-0.6B'
PIN='5eb144179a02acc5e5ba31e748d22b0cf3e303b0'
WEIGHT_SHA='79d6cbd4c98c7bbffe9db2edac07f56cd6637d0d5944b27f6c2b8353840323ea'
PACKAGE_SOURCE_SHA='3314a4e18d71916d2b8e5d9a81c50e31035ea858fb0231e3aa9ed481d3b08ad4'
ALLOWED_RECORD_KEYS={'id','path','duration','start','end','asr_text','phones'}


def validate_pin(revisions):
    pin=(revisions or {}).get(MODEL_ID,PIN)
    if pin!=PIN:raise ValueError('Qwen feature requires the audited immutable official checkpoint pin')
    return pin


def settings():
    return (Path(os.environ.get('PTDIALECT_MLX_VENV','.artifacts/venvs/mlx-asr')).resolve(),
            Path(os.environ.get('PTDIALECT_QWEN_MODEL_DIR',f'.artifacts/models/qwen3-asr-0.6b/{PIN}')).resolve(),
            Path(os.environ.get('PTDIALECT_QWEN_AUDIT','results/infrastructure/qwen3-asr-0.6b-staging.json')).resolve())


def _runtime(venv):
    worker=Path(__file__).with_name('mlx_runtime.py')
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    try:
        descriptor=json.loads(subprocess.check_output([str(venv/'bin/python'),str(worker),'--describe'],env=env,text=True,timeout=30))
    except Exception as exc:raise features.FeatureUnavailable('Isolated MLX runtime unavailable: '+str(exc)) from exc
    versions=descriptor['versions']
    if (descriptor['source_tree_sha256']!=PACKAGE_SOURCE_SHA or versions.get('mlx-qwen3-asr')!='0.4.4'
            or versions.get('mlx')!='0.32.5' or versions.get('mlx-metal')!='0.32.5'):
        raise features.FeatureUnavailable('MLX runtime/source differs from audited package release')
    return descriptor


def identity(duration=10,revisions=None):
    if not np.isfinite(duration) or not 0<float(duration)<=10 or not float(duration).is_integer():
        raise ValueError('Initial Qwen feature condition is whole seconds1through10')
    pin=validate_pin(revisions)
    venv,model_dir,audit_path=settings()
    if not audit_path.is_file():raise features.FeatureUnavailable('Missing verified Qwen staging audit')
    audit=json.loads(audit_path.read_text())
    if audit.get('status')!='staged_verified' or audit.get('model_id')!=MODEL_ID or audit.get('revision')!=pin:
        raise features.FeatureUnavailable('Qwen staging evidence/model pin invalid')
    weights=[item for item in audit['files'] if item['name']=='model.safetensors']
    if len(weights)!=1 or weights[0]['sha256']!=WEIGHT_SHA or not weights[0]['lfs_sha_verified']:
        raise features.FeatureUnavailable('Audited Qwen weight SHA differs from frozen target')
    for item in audit['files']:
        path=model_dir/item['name']
        if not path.is_file() or path.stat().st_size!=item['bytes']:
            raise features.FeatureUnavailable('Staged Qwen asset missing/size changed: '+item['name'])
    runtime=_runtime(venv)
    sources={name:features._digest(Path(__file__).with_name(name)) for name in
             ('mlx_features.py','mlx_runtime.py','feature_dispatch.py')}
    return dict(schema='qwen-mlx-features-v1',feature='qwen_encoder',sample_rate=16000,max_seconds=float(duration),
        device='mlx-metal',dtype='float16 encoder;float32 pooling/cache',feature_width=2048,
        model_id=MODEL_ID,revision=pin,weight_sha256=WEIGHT_SHA,model_files_digest=digest(audit['files']),
        runtime_source_tree_sha256=runtime['source_tree_sha256'],versions=runtime['versions'],
        runtime_python=runtime['python'],runtime_platform=runtime['platform'],
        implementation_sha256=digest(sources),implementation_sources=sources,
        waveform_preprocessing_sha256=features._digest(Path(features.__file__)),waveform_versions=features._versions(),
        pooling='mean and population std over only output_lens valid projected audio_tower states',
        frontend='audited community native128mel400FFT160hop;natural-frame-length',runtime_descriptor=runtime)


def _execute(job_path,venv,timeout=2700,memory_gib=10):
    if not 0<timeout<=2700 or not 0<memory_gib<=10:raise ValueError('Invalid feature worker resource guard')
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    worker=Path(__file__).with_name('mlx_runtime.py')
    started=time.monotonic();peak=0;reason=None
    with Path(job_path).with_suffix('.log').open('w') as log:
        process=subprocess.Popen([str(venv/'bin/python'),str(worker),'--job',str(job_path)],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        while process.poll() is None:
            rss=subprocess.run(['ps','-o','rss=','-p',str(process.pid)],capture_output=True,text=True,check=False).stdout.strip()
            if rss:peak=max(peak,int(rss)*1024)
            if peak>memory_gib*1024**3:reason='sampled_memory_limit'
            elif time.monotonic()-started>timeout:reason='wall_time_limit'
            if reason:
                os.killpg(process.pid,signal.SIGKILL);break
            time.sleep(.25)
        code=process.wait()
    return dict(exit_code=code,reason=reason,sampled_peak_rss_bytes=peak,elapsed_seconds=time.monotonic()-started,
                timeout_seconds=timeout,memory_limit_bytes=int(memory_gib*1024**3),sampling_interval_seconds=.25)


def build_qwen_features(records,cache_dir,duration=10,revisions=None,timeout=2700):
    ids=[record['id'] for record in records]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate Qwen feature IDs')
    if any(set(record)-ALLOWED_RECORD_KEYS for record in records):
        raise ValueError('Qwen feature inputs must exclude labels, speakers, geography and references')
    if not records:return np.empty((0,2048),np.float32),ids
    ident=identity(duration,revisions);venv,model_dir,audit_path=settings()
    audit=json.loads(audit_path.read_text());cache=Path(cache_dir);cache.mkdir(parents=True,exist_ok=True)
    keys=[]
    for record in records:
        segment=json.dumps({'start':record.get('start',0),'end':record.get('end')},sort_keys=True)
        keys.append(hashlib.sha256((json.dumps(ident,sort_keys=True)+features._digest(Path(record['path']))+segment).encode()).hexdigest())
    rows=[None]*len(records);missing=[];event=dict(identity=ident,rows=len(records),computed=0,cache_hits=0,
        model_load_seconds=0.,inference_seconds=0.,processed_audio_seconds=0.,code_commit=revision())
    started=time.monotonic();error=None
    with features._model_lock(cache):
        for index,key in enumerate(keys):
            path=cache/(key+'.npz')
            if path.exists():
                with np.load(path,allow_pickle=False) as stored:row=stored['features']
                if row.shape!=(2048,) or not np.isfinite(row).all():raise ValueError('Invalid cached Qwen vector')
                rows[index]=row;event['cache_hits']+=1
            else:missing.append(index)
        if missing:
            with tempfile.TemporaryDirectory(prefix='qwen-features-',dir=cache) as directory:
                directory=Path(directory);result_path=directory/'result.json';job_records=[]
                for index in missing:
                    # Exactly the established extractor's resampling/window implementation.
                    old=features.MAX_SECONDS
                    try:
                        features.MAX_SECONDS=int(duration);waveform=features._audio(records[index])
                    finally:features.MAX_SECONDS=old
                    wave=directory/(str(index)+'-audio.npy');np.save(wave,waveform.astype(np.float32),allow_pickle=False)
                    job_records.append(dict(id=ids[index],waveform=str(wave.resolve()),output=str((directory/(str(index)+'-features.npy')).resolve())))
                job=dict(model_dir=str(model_dir),model_files=audit['files'],runtime=ident['runtime_descriptor'],records=job_records,result=str(result_path.resolve()))
                job_path=directory/'job.json';write_json(job_path,job)
                guard=_execute(job_path.resolve(),venv,timeout=timeout)
                result=json.loads(result_path.read_text()) if result_path.exists() else {}
                allowed={r['id']:r for r in job_records};by_id={ids[index]:index for index in missing}
                for completed in result.get('completed',[]):
                    cid=completed['id']
                    if cid not in allowed or completed['output']!=allowed[cid]['output']:raise ValueError('Misaligned MLX worker output')
                    index=by_id[cid];row=np.load(completed['output'],allow_pickle=False)
                    if row.shape!=(2048,) or row.dtype!=np.float32 or not np.isfinite(row).all():raise ValueError('Invalid MLX worker vector')
                    destination=cache/(keys[index]+'.npz');temporary=destination.with_suffix('.tmp.npz')
                    np.savez_compressed(temporary,features=row);temporary.replace(destination)
                    destination.with_suffix('.json').write_text(json.dumps(ident,sort_keys=True)+'\n')
                    rows[index]=row;event['computed']+=1
                event.update({k:result.get(k,0) for k in ('model_load_seconds','inference_seconds','processed_audio_seconds','metal_peak_allocated_bytes')})
                event.update(worker_guard=guard,worker_status=result.get('status','no_progress'),valid_token_counts=[r['valid_tokens'] for r in result.get('completed',[])])
                if guard['exit_code']!=0 or result.get('status')!='completed' or any(row is None for row in rows):
                    error=TimeoutError('Qwen MLX feature worker '+str(guard['reason'])) if guard['reason']=='wall_time_limit' else features.FeatureUnavailable('Qwen MLX feature worker failed: '+str(guard)+'; '+job_path.with_suffix('.log').read_text()[-2000:])
        event.update(elapsed_seconds=time.monotonic()-started,status='completed' if error is None else 'failed',
                     real_time_factor=event['inference_seconds']/event['processed_audio_seconds'] if event['processed_audio_seconds'] else None,
                     timing_condition='MLX synchronized frontend+encoder+pooling; excludes canonical waveform prep/model load/cache I/O',
                     feature_cache_keys=keys)
        with (cache/'events.jsonl').open('a') as stream:stream.write(json.dumps(event,sort_keys=True)+'\n')
    if error is not None:raise error
    return np.stack(rows),ids


def probe(manifest,output,cache='.artifacts/features'):
    """Allocated two-training-clip resource gate; never score dev/test audio."""
    from .runner import inference_records
    output=Path(output)
    if output.exists():raise FileExistsError('Do not overwrite Qwen pilot evidence')
    rows=read_jsonl(manifest)
    train=sorted((r for r in rows if r['split']=='train'),key=lambda r:(-min(float(r['duration']),10),r['id']))[:2]
    report=dict(status='probe_running',method_id='D37',started_at=utcnow(),code_commit=revision(),
        selected_training_ids=[r['id'] for r in train],selected_training_digest=digest([r['id'] for r in train]),
        sampling='Two longest10s-capped training clips; no dev/test audio or quality scores',quality_evaluated=False)
    started=time.monotonic()
    event_path=Path(cache)/'events.jsonl'
    event_offset=event_path.stat().st_size if event_path.exists() else 0
    write_json(output,report)
    try:
        if len(train)!=2:raise ValueError('Two genuine training records required')
        matrix,ids=build_qwen_features(inference_records(train),cache,duration=10,timeout=300)
        event=json.loads((Path(cache)/'events.jsonl').read_text().splitlines()[-1])
        if event['computed']!=2 or event['cache_hits'] or matrix.shape!=(2,2048):
            raise ValueError('Pilot requires two uncached2048-dimensional rows')
        cohort=[r for r in rows if r['split'] in {'train','dev'}]
        report.update(status='probe_passed',feature_event=event,feature_identity=event['identity'],
            cohort_train_dev_rows=len(cohort),
            projected_train_dev_inference_seconds_by_rows=event['inference_seconds']/2*len(cohort),
            projected_train_dev_inference_seconds_by_audio=event['real_time_factor']*sum(min(float(r['duration']),10) for r in cohort),
            projection_caveat='Two samples only; exclude model load/canonical waveform I/O/head fitting; gate not a latency-distribution benchmark')
    except Exception as exc:
        report.update(status='timed_out' if isinstance(exc,TimeoutError) else 'probe_failed',error_type=type(exc).__name__,error=str(exc))
        if event_path.exists():
            with event_path.open() as stream:
                stream.seek(event_offset)
                events=[json.loads(line) for line in stream if line.strip()]
            own=[event for event in events if event.get('identity',{}).get('feature')=='qwen_encoder']
            if own:report['feature_event']=own[-1]
    report.update(finished_at=utcnow(),wall_seconds=time.monotonic()-started);write_json(output,report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--cache',default='.artifacts/features')
    report=probe(**vars(parser.parse_args()))
    print(json.dumps({key:report.get(key) for key in ('status','method_id','error','projected_train_dev_inference_seconds_by_rows')},indent=2))
    if report['status']!='probe_passed':raise SystemExit(2)


if __name__=='__main__':main()
