"""Separate D27 AL figures from saved matched-cohort JSON; no model execution."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .active import STRATEGIES
from .io import digest, write_json


def report(root='results/active', output='results/active/d27-summary'):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    groups={}
    for path in sorted(root.glob('*-multi_encoder-D27/*.json')):
        row=json.loads(path.read_text())
        if row.get('status')!='completed' or row.get('detector_method')!='D27':continue
        key=(row['benchmark_identity'],row['evaluation_digest'],row['training_candidate_digest'],tuple(row['labels']))
        groups.setdefault(key,[]).append((path,row))
    all_summaries=[]
    for key, entries in groups.items():
        # Repeated attempts remain linked but cannot be silently averaged as seeds.
        profiles={}
        for path,row in entries:
            pair=(row['strategy'],row['seed'])
            if pair in profiles:raise ValueError('Duplicate completed D27 AL seed/strategy requires explicit selection')
            profiles[pair]=(path,row)
        if set(profiles)!={(s,seed) for s in STRATEGIES for seed in (17,42,73)}:
            raise ValueError('D27 report requires the complete six-policy/three-seed design')
        directory=output/key[0][:12];directory.mkdir(parents=True,exist_ok=True)
        first=entries[0][1];national=len(first['labels'])==2
        title=('National two-variety' if national else f"Exploratory {len(first['labels'])}-label regional")+' validation'
        fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
        summaries=[]
        for index,strategy in enumerate(STRATEGIES):
            runs=[profiles[(strategy,seed)][1] for seed in (17,42,73)]
            xx=np.array([[round['labeled_seconds']/60 for round in run['rounds']] for run in runs])
            yy=np.array([[round['metrics']['speaker_balanced_macro_f1'] for round in run['rounds']] for run in runs])
            auc=np.array([run['area_under_learning_curve'] for run in runs])
            line=axes[0].plot(xx.mean(0),yy.mean(0),'o-',label=strategy)[0]
            axes[0].fill_between(xx.mean(0),yy.min(0),yy.max(0),alpha=.10,color=line.get_color())
            axes[1].errorbar(index,auc.mean(),yerr=[[auc.mean()-auc.min()],[auc.max()-auc.mean()]],fmt='o',capsize=4,color=line.get_color())
            axes[1].scatter([index]*3,auc,s=16,color=line.get_color(),alpha=.6)
            summaries.append(dict(strategy=strategy,mean_aulc=float(auc.mean()),min_aulc=float(auc.min()),max_aulc=float(auc.max()),
                seeds={str(run['seed']):run['area_under_learning_curve'] for run in runs},
                mean_final_f1=float(yy[:,-1].mean()),minimum_final_f1=float(yy[:,-1].min()),maximum_final_f1=float(yy[:,-1].max())))
        axes[0].set(xlabel='Revealed capped audio minutes (mean actual budget)',ylabel='Speaker-balanced utterance macro-F1',ylim=(0,1),title='Actual D27 equal three-head detector')
        axes[0].legend(fontsize=8,ncol=2)
        axes[1].set(xticks=range(6),xticklabels=STRATEGIES,ylim=(0,1),ylabel='Normalized realized-budget AULC',title='Three seeds; points/ranges are not confidence intervals')
        axes[1].tick_params(axis='x',rotation=35)
        fig.suptitle(title+f"; {first['rounds'][0]['metrics']['speakers']} held-out speakers")
        for extension in ('png','svg'):fig.savefig(directory/f'learning-curves.{extension}',dpi=170)
        plt.close(fig)
        sources=[dict(path=str(path),sha256=__import__('hashlib').sha256(path.read_bytes()).hexdigest()) for path,row in entries]
        evidence=dict(benchmark_identity=key[0],evaluation_digest=key[1],training_candidate_digest=key[2],labels=list(key[3]),
            detector_method='D27',summaries=summaries,sources=sources,sources_digest=digest(sources),
            interpretation='Retrospective oracle-assisted label reveal; seed ranges only; no significance or live-annotation claim')
        write_json(directory/'summary.json',evidence)
        ranked=sorted(summaries,key=lambda row:row['mean_aulc'],reverse=True)
        lines=[f'# D27 active learning: {title}','',f"Labels: `{', '.join(first['labels'])}`.",'',
            '![Separate D27 learning curves](learning-curves.png)','',
            '| Policy | Mean AULC | Three-seed range | Mean final F1 |','|---|---:|---:|---:|']
        for row in ranked:lines.append(f"| {row['strategy']} | {row['mean_aulc']:.4f} | {row['min_aulc']:.4f}–{row['max_aulc']:.4f} | {row['mean_final_f1']:.4f} |")
        lines+=['','Three-seed ranges are descriptive. The curve joins seed-mean scores at seed-mean actual audio budgets; realized budgets differ across seeds. Oracle-assisted class coverage can exceed the initial target, and whole speaker groups are indivisible. All retained queried audio is charged once, capped at ten seconds per clip. This is simulated label reveal, not newly annotated speech or evidence of statistical superiority.','',
            'These figures contain only the actual D27 detector. Earlier Whisper-linear results use a different feature representation and classifier; committee also has a different definition. They remain separate historical evidence. No sealed test scores enter these plots.','',
            'Sources: [JSON with all input hashes](summary.json).', '']
        (directory/'README.md').write_text('\n'.join(lines))
        all_summaries.append(evidence)
    write_json(output/'index.json',dict(cohorts=all_summaries))
    return all_summaries


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',default='results/active');parser.add_argument('--output',default='results/active/d27-summary')
    report(**vars(parser.parse_args()))
