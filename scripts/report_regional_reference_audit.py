"""Render concentration diagnosis from committed public DEV audit aggregates only."""
from pathlib import Path
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ptdialect.io import read_committed_json

ROOT=Path('results/data/regional-reference-audit')
SOURCE=ROOT/'source-tables.json'


def main():
    report=read_committed_json(SOURCE);value=report['labels']['pt-BR-interior_sp'];accounts=value['account_summaries']
    if len(accounts)!=2 or [a['clips'] for a in accounts]!=[1,20] or [a['reference_words'] for a in accounts]!=[6,170]:
        raise ValueError('Narrative is tied to the audited exact sparse-support pattern; do not reuse on changed data')
    models=['large-v3','medium','small','parakeet','qwen3-asr-0.6b'];names=['Whisper large-v3','Whisper medium','Whisper small','Parakeet','Qwen3-ASR']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(12,5.9),gridspec_kw={'width_ratios':[.8,1.4]})
    axes[0].bar([0,1],[a['clips'] for a in accounts],color=['#B35806','#2166AC'])
    axes[0].set(xticks=[0,1],xticklabels=['Anonymous account 1\n1 clip / 6 reference words','Anonymous account 2\n20 clips / 170 reference words'],ylabel='DEV clip count',ylim=(0,24),title='Unequal clips, equal account weight')
    for i,a in enumerate(accounts):axes[0].text(i,a['clips']+.6,str(a['clips']),ha='center')
    axes[0].text(.5,.94,'Each account =50% of Interior SP weight',ha='center',va='top',transform=axes[0].transAxes,fontsize=10)
    x=np.arange(len(models));width=.28
    for i,a in enumerate(accounts):axes[1].bar(x+(i-.5)*width,[a['models'][m]['wer'] for m in models],width=width,color=['#B35806','#2166AC'][i],label=f"Account {i+1}: {a['clips']} clip"+('s' if a['clips']>1 else ''))
    axes[1].scatter(x,[value['speaker_macro_WER'][m] for m in models],marker='D',color='black',s=28,label='Original two-account mean',zorder=4)
    axes[1].set(xticks=x,xticklabels=names,ylabel='Original normalized WER (can exceed1)',ylim=(0,1.95),title='Original errors concentrated in one account')
    axes[1].tick_params(axis='x',rotation=20);axes[1].legend(frameon=False,fontsize=9,loc='upper right')
    for ax in axes:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('Interior SP DEV outlier: one six-word clip carries half the class weight',fontsize=14,weight='bold',y=.98)
    fig.text(.5,.025,'One of two account proxies contributes 50% of this class and 10% of five-label macro weight.\nSource joins/hashes pass; exact error cause remains unadjudicated. No clip removed, reference corrected or policy changed.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.15,1,.9))
    for extension in ('png','svg'):
        path=ROOT/f'account-concentration.{extension}';fig.savefig(path,dpi=180,bbox_inches='tight')
        if extension=='svg':path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
    plt.close(fig)
    rows=['# Interior SP outlier diagnosis: support concentration','',
        'The high Interior SP speaker-macro WER is concentrated in one account with **one six-word DEV clip**. The other account has20 clips/170 reference words. The official metric weights the two accounts equally, so that single clip supplies **50% of the class weight and10% of the five-label speaker-then-label macro weight**. It is only1/21 of this class’s clips and1/142 of all DEV clips. This is metric sensitivity to sparse account support, not an accent-wide difficulty finding.','',
        '![Account support and unchanged original WER](account-concentration.png)','',
        '| Existing model | One-clip account WER | Twenty-clip account WER | Original two-account mean |','|---|---:|---:|---:|']
    for m,name in zip(models,names):rows.append(f"| {name} | {accounts[0]['models'][m]['wer']:.4f} | {accounts[1]['models'][m]['wer']:.4f} | {value['speaker_macro_WER'][m]:.4f} |")
    rows+=['',
        'All142 DEV audio hashes and headers passed; all142 matched source sentence text, sentence ID, contributor key, accent and variant exactly. No replacement-character, nonwhitespace-control, markup, line-break, digit or implausibly high-reference-rate flag occurred. The Interior SP source rows have2–4 upvotes and zero downvotes, which are volunteer votes rather than expert reference adjudication. These checks find no join/header/format error; they cannot establish that a recording faithfully says its supplied sentence.','',
        f"The single-clip account has RMS {accounts[0]['mean_rms']:.3f}, versus mean {accounts[1]['mean_rms']:.3f} for the twenty-clip account; it is not a near-zero-volume case. Whole-class quiet/fullscale proxies and the other labels are retained in [source tables](source-tables.json). Higher amplitude is not proof of noise, clipping, multiple voices or an incorrect reference; no subjective listening/semantic adjudication was performed.",'',
        'The declared high-machine-agreement/reference-disagreement flag found zero Interior SP clips and two clips elsewhere (one Mineiro, one Carioca). Across the Interior SP class,14/21 clips have at least four exactly agreeing normalized hypotheses. Machine agreement can reflect shared errors, while model disagreement can reflect content, recording or vocabulary. Neither is ground truth. All possible examples remain private and unadjudicated; no source sentence or machine output is published.','',
        '**Disposition remains unchanged_full_benchmark.** No alternate score with the difficult clip removed is calculated. Every original model WER, selection, route, normalization and calibration remains untouched. A future Portuguese-proficient human audio/reference review would need a separately declared, versioned procedure; even a corrected future cohort would not retroactively improve these frozen results.','',
        'The [full audit](README.md), [aggregate source tables](source-tables.json) and [QA](qa.json) preserve the five complete existing model outputs’ source identities, DSP/source/word-length summaries and anonymous account edit concentration for all classes. The script reads this committed aggregate only; it does not open private text/audio or run a model.','']
    text='\n'.join(rows)
    for a,b in [('has20','has 20'),('and10%','and 10%'),('only1/21','only 1/21'),('and1/142','and 1/142'),('All142','All 142'),('all142','all 142'),('have2–4','have 2–4'),('class,14/21','class, 14/21')]:text=text.replace(a,b)
    (ROOT/'DIAGNOSIS.md').write_text(text)
    provenance={'schema':'regional-reference-aggregate-figure-v1','source_table_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'aggregate_only':True,'new_reference_adjudication_or_score_selection':False}
    (ROOT/'figure-provenance.json').write_text(json.dumps(provenance,sort_keys=True,indent=2)+'\n')

if __name__=='__main__':main()
