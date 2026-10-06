"""Preregistered fixed four-encoder saved-validation diagnostic; no model execution."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from .aggregation_analysis import parse_predictions,_f1
from .benchmark import DataError
from .cohort_reporting import cohort_spec
from .io import digest,revision,utcnow,write_json
from .metrics import detection_metrics

WEIGHTS={'D27':.75,'D37':.25}


def align_pair(d27,d37):
    if d27.get('method_id')!='D27' or d37.get('method_id')!='D37':raise DataError('Explicit original D27 and D37 required')
    if d27.get('feature')!='multi_encoder' or d37.get('feature')!='qwen_encoder':raise DataError('Source feature family differs from declared diagnostic')
    if any(r.get('estimator_parameters',{}) or r.get('feature_model_overrides',{}) for r in (d27,d37)):
        raise DataError('Fixed diagnostic requires original default-C/checkpoint configurations, not selected variants')
    spec=cohort_spec(d27)
    if spec is None or spec!=cohort_spec(d37):raise DataError('Exact saved validation cohorts differ')
    first,second=d27.get('benchmark_identity'),d37.get('benchmark_identity')
    if first and second:
        if first!=second:raise DataError('Portable benchmark identities differ')
        proof='same portable benchmark identity'
    elif d27.get('manifest_digest') and d27['manifest_digest']==d37.get('manifest_digest'):
        proof='missing legacy portable identity; exact nonempty full-manifest digest match'
    else:raise DataError('Dataset identity needs matching portable IDs or exact nonempty legacy manifest proof')
    ids,speakers,y,p27=parse_predictions(d27)
    ids37,speakers37,y37,p37=parse_predictions(d37)
    mapping={value:i for i,value in enumerate(ids37)}
    if set(ids)!=set(ids37):raise DataError('Anonymous clip sets differ')
    order=np.asarray([mapping[value] for value in ids],dtype=int)
    if not np.array_equal(speakers,speakers37[order]) or not np.array_equal(y,y37[order]):
        raise DataError('Anonymous clip/group/reference pairing differs')
    for source,p in ((d27,p27),(d37,p37)):
        actual=_f1(y,p if source is d27 else p[order],speakers,len(source['labels']))
        saved=source.get('metrics',{}).get('speaker_balanced_macro_f1')
        if saved is not None and not np.isclose(actual,saved,atol=1e-9):raise DataError('Recomputed source F1 differs from saved evidence')
    return spec,proof,ids,speakers,y,p27,p37[order]


def resample_group_indices(y,speakers,rng):
    groups={group:np.flatnonzero(speakers==group) for group in sorted(set(speakers))}
    strata={label:[group for group,ix in groups.items() if int(y[ix[0]])==label] for label in sorted(set(y))}
    indices=[];new_groups=[];draw=0
    for values in strata.values():
        for group in rng.choice(values,len(values),replace=True):
            ix=groups[group];indices.extend(ix);new_groups.extend([f'draw-{draw}']*len(ix));draw+=1
    return np.asarray(indices,dtype=int),np.asarray(new_groups)


def paired_intervals(y,probabilities,speakers,n=1000,seed=42):
    if n<1:raise ValueError('At least one paired bootstrap replicate required')
    rng=np.random.default_rng(seed);deltas={name:[] for name in ('D27','D37')}
    for _ in range(n):
        ix,groups=resample_group_indices(y,speakers,rng)
        scores={name:_f1(y[ix],p[ix],groups,p.shape[1]) for name,p in probabilities.items()}
        for name in deltas:deltas[name].append(scores['fixed_four_encoder']-scores[name])
    return {name:dict(low=float(np.quantile(values,.025)),high=float(np.quantile(values,.975)),
        replicates=n,seed=seed,confidence_level=.95,unit='supplied speaker group; all original per-clip outcomes retained',
        paired=True,stratified_by_reference_class=True,repeated_group_copies_have_distinct_bootstrap_IDs=True,
        interpretation='Descriptive percentile uncertainty in this small fixed validation cohort; no formal superiority claim') for name,values in deltas.items()}


def analyze(d27_path,d37_path,output='results/fusion',n=1000,seed=42):
    paths=[Path(d27_path),Path(d37_path)]
    if any('-test-' in path.name for path in paths):raise DataError('Sealed-test paths are outside this validation diagnostic')
    blobs=[path.read_bytes() for path in paths];sources=[json.loads(blob) for blob in blobs]
    spec,proof,ids,speakers,y,p27,p37=align_pair(*sources)
    probabilities={'D27':p27,'D37':p37,'fixed_four_encoder':WEIGHTS['D27']*p27+WEIGHTS['D37']*p37}
    metrics={name:detection_metrics(y,p,speakers,sources[0]['labels']) for name,p in probabilities.items()}
    intervals=paired_intervals(y,probabilities,speakers,n,seed)
    differences={name:metrics['fixed_four_encoder']['speaker_balanced_macro_f1']-metrics[name]['speaker_balanced_macro_f1'] for name in ('D27','D37')}
    directory=Path(output)/(digest(spec)[:16]+'-fixed-four-encoder');directory.mkdir(parents=True,exist_ok=True)
    artifact=dict(status='completed_diagnostic',diagnostic_id='fixed_four_encoder_equal_vote',new_method_count=0,
        generated_at=utcnow(),analysis_code_commit=revision(),analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cohort=spec,dataset_identity_proof=proof,weights=WEIGHTS,weights_fitted=False,weight_search=False,
        decision_unit='original validation clip; equal total weight per supplied speaker group',
        closed_set_metrics=metrics,differences=differences,paired_bootstrap=intervals,
        source_runs=[dict(method_id=r['method_id'],run_id=r['run_id'],code_commit=r['code_commit'],path=str(path),
                         raw_file_sha256=hashlib.sha256(blob).hexdigest(),canonical_digest=digest(r)) for path,blob,r in zip(paths,blobs,sources)],
        predictions=[dict(id_hash=cid,speaker_hash=str(speakers[i]),reference=sources[0]['labels'][int(y[i])],
                     probabilities=probabilities['fixed_four_encoder'][i].tolist()) for i,cid in enumerate(ids)],
        confidence_status='uncalibrated',outside_cohort_generalization_validated=False,
        limitations=['Adaptive diagnostic declared after component scores, not an initial preregistered primary method.',
                     'Fixed .75 original D27 + .25 D37 only; no weight/grid/parameter search or model retraining.',
                     'Same utterance and audio budget as component runs; no speaker-level utterance aggregation.',
                     'Only existing saved label set is supported; unknown varieties are not validated.',
                     'Not a runnable model/refit recipe or sealed-test candidate until separately implemented and frozen.'])
    write_json(directory/'analysis.json',artifact)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
    names=list(probabilities);values=[metrics[name]['speaker_balanced_macro_f1'] for name in names]
    bars=axes[0].bar(range(3),values,color=['#648295','#a2abb3','#d85b31'])
    for bar,value in zip(bars,values):axes[0].text(bar.get_x()+bar.get_width()/2,value+.015,f'{value:.4f}',ha='center')
    axes[0].set(xticks=range(3),xticklabels=['Original D27','D37 Qwen','Fixed four-encoder'],ylim=(0,1.05),ylabel='Speaker-balanced per-clip macro-F1',title='Same validation clips and evidence budget')
    for i,name in enumerate(('D27','D37')):
        interval=intervals[name];axes[1].plot([interval['low'],interval['high']],[i,i],lw=2);axes[1].scatter(differences[name],i)
    axes[1].axvline(0,color='gray',lw=1);axes[1].set(yticks=[0,1],yticklabels=['Fusion − D27','Fusion − D37'],xlabel='Macro-F1 difference',title=f'Paired class-stratified group bootstrap ({n})')
    fig.suptitle(f"Adaptive fixed soft-vote diagnostic: {len(sources[0]['labels'])} labels, {len(set(speakers))} groups, {len(ids)} clips\nWeights fixed before fusion scoring; validation only",fontsize=11)
    for ext in ('png','svg'):fig.savefig(directory/f'comparison.{ext}',dpi=160,bbox_inches='tight')
    plt.close(fig)
    lines=['# Adaptive fixed four-encoder diagnostic','',
        '`p = 0.75 × original D27 + 0.25 × D37`. D27 already equally averages XLS-R, WavLM and Whisper; this is an equal four-head probability vote. No weights are fitted or searched. It is a saved-validation diagnostic, not a new primary method, independently assessed result or runnable model.','',
        f"Labels: `{', '.join(sources[0]['labels'])}`. {len(ids)} original clips and {len(set(speakers))} supplied groups; same per-clip duration cap and training/evaluation IDs as both sources. No extra audio or per-speaker utterance aggregation.",'',
        '![Fixed saved-probability comparison](comparison.png)','',
        '[SVG](comparison.svg) · [Anonymous probabilities, source hashes and complete metrics](analysis.json)','',
        '| Saved source/diagnostic | Closed-set macro-F1 |','|---|---:|',
        *[f'| {name} | {value:.6f} |' for name,value in zip(names,values)],'',
        '| Comparison | Difference | Paired 95% percentile interval |','|---|---:|---|',
        *[f"| Fusion minus {name} | {differences[name]:+.6f} | [{intervals[name]['low']:+.6f}, {intervals[name]['high']:+.6f}] |" for name in ('D27','D37')],'',
        'Intervals resample the same whole groups within reference class for all three outcomes, with a new group ID per repeated draw to preserve multiplicity. They describe uncertainty under a small fixed read-speech cohort and support no formal superiority or SOTA claim. Confidence is uncalibrated; the closed set excludes unrepresented Portuguese varieties. No test access, source training, weight search or English/ASR result is involved.','',
        'A promising diagnostic would require a separate runnable four-encoder implementation, training/refit protocol and frozen final evaluation. No result here automatically changes model selection.','',
        'Sources:',*[f"- [{source['run_id']}]({os.path.relpath(path.resolve(),directory.resolve())})" for path,source in zip(paths,sources)]]
    (directory/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return artifact,directory


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--d27',required=True);parser.add_argument('--d37',required=True)
    parser.add_argument('--output',default='results/fusion');parser.add_argument('--bootstrap',type=int,default=1000);parser.add_argument('--seed',type=int,default=42)
    args=vars(parser.parse_args());args['n']=args.pop('bootstrap');args['d27_path']=args.pop('d27');args['d37_path']=args.pop('d37')
    artifact,directory=analyze(**args)
    print(json.dumps(dict(output=str(directory),differences=artifact['differences'],metrics={k:v['speaker_balanced_macro_f1'] for k,v in artifact['closed_set_metrics'].items()}),indent=2))


if __name__=='__main__':main()
