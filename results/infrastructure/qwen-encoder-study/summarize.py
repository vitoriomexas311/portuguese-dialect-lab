"""Reproduce Qwen detector comparison from saved dev JSON/events only; no models/audio."""
import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime,timezone

IDS=('D02','D09','D11','D27','D34','D36','D37')
FIELDS=('labels','benchmark_identity','benchmark_track','training_digest','evaluation_digest','condition_seconds','labeled_fraction','seed')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--results-root',required=True);parser.add_argument('--events',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();root=Path(args.results_root);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for path in sorted((root/'experiments').glob('D*/*.json')):
        row=json.loads(path.read_text())
        if row.get('status')=='completed' and row.get('evaluation_split')=='dev':
            row['_path']=str(path.relative_to(root));row['_sha256']=hashlib.sha256(path.read_bytes()).hexdigest();rows.append(row)
    qwen=[r for r in rows if r['method_id']=='D37' and r['seed']==42 and r['condition_seconds']==10 and r['labeled_fraction']==.8]
    if len(qwen)!=2:raise ValueError('Expected exactly two original D37 screening cohorts')
    cohorts=[]
    for target in sorted(qwen,key=lambda r:len(r['labels'])):
        matched=[r for r in rows if r['method_id'] in IDS and all(r.get(k)==target.get(k) for k in FIELDS if k!='benchmark_identity') and (r.get('benchmark_identity')==target.get('benchmark_identity') or r.get('benchmark_identity') is None and bool(r.get('manifest_digest')) and r['manifest_digest']==target.get('manifest_digest'))]
        selected={}
        for row in matched:
            key=row['method_id']
            if key not in selected or row['metrics']['speaker_balanced_macro_f1']>selected[key]['metrics']['speaker_balanced_macro_f1']:selected[key]=row
        points=[]
        for mid in IDS:
            if mid not in selected:continue
            row=selected[mid]
            points.append(dict(method_id=mid,run_id=row['run_id'],macro_f1=row['metrics']['speaker_balanced_macro_f1'],
                parameters=row.get('estimator_parameters',{}),checkpoint_override=row.get('feature_model_overrides',{}),
                evidence_path=row['_path'],evidence_sha256=row['_sha256'],code_commit=row['code_commit'],
                cohort_identity_proof='exact portable identity' if row.get('benchmark_identity') else 'legacy missing portable identity; exact nonempty manifest digest matches D37',manifest_digest=row.get('manifest_digest')))
        cohorts.append(dict(cohort={k:target.get(k) for k in FIELDS},evaluation_clips=target['metrics']['clips'],evaluation_groups=target['metrics']['speakers'],
            training_clips=target['training_clips'],training_groups=target['training_speakers'],points=points))
    event_bytes=Path(args.events).read_bytes();events=[]
    wanted=qwen[0]['feature_identities'][0]['implementation_sha256']
    for line,raw in enumerate(event_bytes.decode().splitlines(),1):
        row=json.loads(raw)
        if row.get('identity',{}).get('feature')=='qwen_encoder' and row['identity']['implementation_sha256']==wanted:
            events.append(dict(event_line=line,event_sha256=hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest(),event=row))
    if len(events)!=3:raise ValueError('Expected pilot, regional and national Qwen events')
    result=dict(generated_at=datetime.now(timezone.utc).isoformat(),selection='Highest saved development score per named method within exact cohort; adaptive configuration maxima, not independent assessment',
        cohorts=cohorts,feature_events=events,source_event_prefix_bytes=len(event_bytes),source_event_prefix_sha256=hashlib.sha256(event_bytes).hexdigest(),
        limitations=['Two tasks remain separate; no cross-task winner or30-dialect accuracy.',
                     'Legacy missing portable IDs are admitted only with the same nonempty full-manifest digest plus all other cohort fields.',
                     'Single seed; small self-reported contributor groups; no new uncertainty interval or significance claim.',
                     'MLX Metal timings are frontend estimates, not CPU-controlled latency comparisons or ASR performance.',
                     'Qwen regional probe is a negative outcome; no conclusion about its transcript quality follows.'])
    (out/'source.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),sharey=True)
    for ax,cohort in zip(axes,cohorts):
        points=cohort['points'];x=list(range(len(points)))
        bars=ax.bar(x,[p['macro_f1'] for p in points],color=['#d85b31' if p['method_id']=='D37' else '#648295' for p in points])
        ax.set_xticks(x,[p['method_id'] for p in points]);ax.set_ylim(0,1.07)
        for bar,point in zip(bars,points):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.015,f"{point['macro_f1']:.3f}",ha='center',fontsize=9)
        scope='Two national varieties' if len(cohort['cohort']['labels'])==2 else 'Five Brazilian regional self-reports'
        ax.set_title(f"{scope}\n{cohort['evaluation_groups']} dev groups / {cohort['evaluation_clips']} clips",fontsize=11)
        ax.set_xlabel('Matched validation configurations; D37 highlighted');ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Speaker-balanced closed-set macro-F1')
    fig.suptitle('Frozen Qwen audio-tower probe: strong coarse separation, weak regional result',fontsize=12)
    fig.text(.5,.005,'Separate tasks • 10 s maximum • seed 42 • 80% labeled training groups • validation only • no new significance claim',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.93))
    for extension in ('png','svg'):fig.savefig(out/f'comparison.{extension}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    text=['# Frozen Qwen audio-tower detection: measured outcomes','',
        '**Negative regional finding:** D37 macro-F1 is 0.324384 on five Brazilian self-report labels, below the matched fusion/Whisper baselines. It is not promoted for regional detection. National-variety separation is much stronger, but is a different easier task and does not validate worldwide Portuguese dialect coverage.','',
        '![Separate matched validation comparisons](comparison.png)','',
        '[SVG](comparison.svg) · [Saved source/identity/event table](source.json) · [Real resource gate](../qwen-encoder-probe.json)','',
        'Older runs missing a portable benchmark ID are included only when their full nonempty manifest digest exactly matches D37 and every other listed cohort field matches; the source table marks that proof. Original result JSON is not modified.', '',
        'These are single-seed closed-set development points, with the highest observed configuration per named comparator. C/checkpoint variants are retained below; adaptive maxima are not independent assessment. No test audio, new significance claim or calibration guarantee is involved.','']
    for cohort in cohorts:
        text += [f"## {'National varieties' if len(cohort['cohort']['labels'])==2 else 'Brazilian regional self-reports'}",'',
            f"Labels: `{', '.join(cohort['cohort']['labels'])}`. Training: {cohort['training_clips']} clips / {cohort['training_groups']} groups; development: {cohort['evaluation_clips']} clips / {cohort['evaluation_groups']} groups.",'',
            f"Training digest `{cohort['cohort']['training_digest']}`; evaluation digest `{cohort['cohort']['evaluation_digest']}`.",'',
            '| Method | Macro-F1 | C override | Checkpoint override | Exact saved evidence |','|---|---:|---|---|---|']
        for point in cohort['points']:
            text.append(f"| {point['method_id']} | {point['macro_f1']:.6f} | `{json.dumps(point['parameters'],sort_keys=True)}` | `{json.dumps(point['checkpoint_override'],sort_keys=True)}` | [{point['run_id']}](../../{point['evidence_path']}) |")
        text.append('')
    text += ['## Actual resource/timing evidence','',
        '| Event | Rows | Uncached / cached | Inference seconds | Audio seconds | Inference RTF | Sampled RSS GiB | Metal peak GiB |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,item in zip(('Two-clip training pilot','Regional cohort extraction','National cohort extraction'),events):
        e=item['event'];guard=e['worker_guard']
        text.append(f"| {name} | {e['rows']} | {e['computed']} / {e['cache_hits']} | {e['inference_seconds']:.3f} | {e['processed_audio_seconds']:.3f} | {e['real_time_factor']:.6f} | {guard['sampled_peak_rss_bytes']/1024**3:.3f} | {e['metal_peak_allocated_bytes']/1024**3:.3f} |")
    text += ['',
        'Pilot total wall time 5.18 s; regional screening 37.01 s; national screening 20.60 s. Model-load times are separately recorded in source events. Steady-state full-batch inference is faster than the cold two-clip extrapolation; the pilot was a resource gate, not a reliable throughput distribution. Timings synchronize MLX work and include native mel, tower and pooling, excluding canonical waveform preparation, model loading and cache I/O. Metal allocator and sampled RSS are separate overlapping measures, not summed memory accounting. No CPU/GPU speed equivalence is claimed; the existing CPU-only near-tie cost table leaves this frontend unknown.',
        '',
        'The first regional batch reused 2 pilot vectors. The national batch reused 46 vectors with identical audio/config identity; legitimate cross-cohort feature reuse does not consume labels or train a representation on development data. Heads fit training rows only. All vectors are 2,048-dimensional, finite and keyed by original audio hash, fixed model revision, runtime/source and preprocessing identity. Model assets and vectors remain ignored local artifacts.',
        '',
        'Both saved trusted classifier artifacts were inspected without speech inference: correct 2,048 input width, exactly one Qwen identity and explicit official revision 5eb144179a02acc5e5ba31e748d22b0cf3e303b0. No decoder/transcription inference or English translation was evaluated by these runs. These results cannot establish an ASR quality ranking.']
    (out/'README.md').write_text('\n'.join(text)+'\n')

if __name__=='__main__':main()
