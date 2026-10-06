"""Experimental generic Qwen ASR resource smoke or matched development-only study."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
from .asr_study import asr_metrics,study_identity
from .benchmark import balanced_subset,benchmark_identity,validate_isolation
from .io import digest,read_jsonl,revision,utcnow,write_json,write_jsonl
from .qwen_asr import transcribe_batch


def run(manifest,*,mode='smoke',limit_per_label=50,output_root='.artifacts/qwen-asr-studies',evidence_root='results/asr'):
    if mode not in {'smoke','dev'}:raise ValueError('Experimental Qwen supports training smoke/dev only; sealed test unsupported')
    if not isinstance(limit_per_label,int) or limit_per_label<=0:raise ValueError('Positive maximum per label required')
    records=read_jsonl(manifest);validate_isolation(records)
    if mode=='smoke':
        chosen=sorted((r for r in records if r['split']=='train' and 3<=r['duration']<=10),
                      key=lambda r:(-r['duration'],r['id']))[:2]
        if len(chosen)!=2:raise ValueError('Smoke requires two eligible training clips')
    else:
        # Same fixed sampling as native asr_study.run; no reference-driven selection.
        chosen=balanced_subset([r for r in records if r['split']=='dev' and 3<=r['duration']<=10],limit_per_label)
        if not chosen:raise ValueError('No matched3–10s development utterances')
    stamp=utcnow().replace(':','').replace('-','').replace('.','')
    run_id=f'mlx-qwen3-asr-0.6b-transcribe-none-generic-{mode}-{stamp}'
    directory=Path(output_root)/run_id;directory.mkdir(parents=True)
    public=Path(evidence_root)/(run_id+'.json')
    result=dict(run_id=run_id,status='running',code_commit=revision(),created_at=utcnow(),
        model='qwen3-asr-0.6b',backend='mlx-qwen3-asr/metal',task='transcribe',translator=None,condition='generic',
        split='train' if mode=='smoke' else 'dev',mode=mode,benchmark_identity=benchmark_identity(records),
        study_identity=study_identity(records),evaluation_digest=digest([r['id'] for r in chosen]),clips=len(chosen),
        beam_size=None,max_new_tokens=256,maximum_per_label=limit_per_label if mode=='dev' else None,
        clip_duration_range_seconds=[3,10],private_output=str(directory),
        label_levels=sorted({r.get('label_level','unspecified') for r in chosen}),
        dialect_conditioning=False,translation_supported=False,
        source_revision_kind='audited wheel/tree SHA256; not a fabricated40-character Git revision')
    write_json(public,result);started=time.monotonic()
    try:
        sanitized=[{key:r[key] for key in ('id','path','duration','start','end') if key in r} for r in chosen]
        native=transcribe_batch(sanitized,directory/'batch',timeout=300 if mode=='smoke' else 2700)
        result['native_runs']=[{k:v for k,v in native.items() if k not in {'predictions','requested_ids','worker_progress'}}]
        result['runtime_identity']=native['identity']
        result['progress_counts']={k:native[k] for k in ('requested_clips','completed_clips','cached_clips','computed_clips')}
        # Preserve actual private partial transcripts even if a later utterance fails.
        lookup={row['id']:row for row in chosen};rows=[]
        for prediction in native['predictions']:
            record=lookup[prediction['id']]
            rows.append(dict(id=record['id'],speaker_id=record['speaker_id'],label=record['label'],task='transcribe',
                prediction=prediction['text'],reference_pt=record.get('text'),reference_en=None,
                audio_seconds=prediction['audio_seconds'],prompt=None,finish_reason=prediction['finish_reason'],
                truncated=prediction['truncated'],language=prediction['language']))
        write_jsonl(directory/'predictions.jsonl',rows)
        if native['status']!='completed':
            result.update(status=native['status'],error=native.get('error'),asr_metrics={'status':'unmeasured','reason':'Incomplete batch; no partial-cohort quality score'})
        elif [r['id'] for r in rows]!=[r['id'] for r in chosen]:raise ValueError('Qwen study prediction order mismatch')
        else:
            result.update(status='smoke_passed' if mode=='smoke' else 'completed',
                termination_counts={name:sum((r['finish_reason'] or 'unknown')==name for r in rows) for name in sorted({r['finish_reason'] or 'unknown' for r in rows})},
                truncated_clips=sum(bool(r['truncated']) for r in rows),
                asr_metrics={'status':'unmeasured','reason':'Training resource smoke is not a development quality result'} if mode=='smoke' else asr_metrics(rows),
                translation_metrics={'status':'unmeasured','reason':'Qwen adapter provides Portuguese ASR only; no English translation tested'})
    except Exception as exc:
        result.update(status='failed',error_type=type(exc).__name__,error=str(exc),asr_metrics={'status':'unmeasured','reason':'Study failed'})
    result.update(finished_at=utcnow(),wall_seconds=time.monotonic()-started)
    write_json(public,result)
    return result,public


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--manifest',required=True)
    parser.add_argument('--mode',choices=('smoke','dev'),default='smoke')
    parser.add_argument('--limit-per-label',type=int,default=50)
    parser.add_argument('--output-root',default='.artifacts/qwen-asr-studies')
    parser.add_argument('--evidence-root',default='results/asr')
    result,path=run(**vars(parser.parse_args()))
    print(json.dumps({k:result.get(k) for k in ('run_id','status','asr_metrics','error')},indent=2))
    if result['status'] not in {'completed','smoke_passed'}:raise SystemExit(2)


if __name__=='__main__':main()
