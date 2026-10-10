"""Committed DEV-only label-budget/data-growth report; no model/test inputs."""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

from .io import read_committed_json,write_json,utcnow,revision,digest


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_point(row,recipe,task,context,budget,benchmark):
    pins={i['model_id']:i['revision'] for i in row.get('feature_identities',[]) if 'model_id' in i}
    if (row.get('status')!='completed' or row.get('evaluation_split')!='dev' or row.get('seed')!=42 or row.get('condition_seconds')!=10
            or row.get('method_id')!=recipe['method_id'] or row.get('labeled_fraction')!=budget or row.get('benchmark_identity')!=benchmark
            or row.get('training_digest')!=context['labeled']['ordered_id_digest'] or row.get('evaluation_digest')!=context['dev']['ordered_id_digest']
            or row.get('training_clips')!=context['labeled']['clips'] or row.get('training_speakers')!=context['labeled']['groups']
            or row.get('evaluation_clips')!=context['dev']['clips'] or row.get('metrics',{}).get('speakers')!=context['dev']['groups']
            or row.get('estimator_parameters',{})!=recipe['estimator_parameters'] or row.get('feature_model_overrides',{})!=recipe['feature_model_overrides']
            or pins!=recipe['feature_revisions'] or (recipe['method_id']=='D38' and row.get('feature_routing')!=recipe.get('feature_routing'))):
        raise ValueError('DEV evidence differs from committed recipe/population: '+task)
    return True


def point(row,path,recipe,task,context,budget,benchmark,data_choice='original'):
    validate_point(row,recipe,task,context,budget,benchmark)
    metrics=row['metrics']
    return {'task':task,'data_choice':data_choice,'recipe_id':recipe['recipe_id'],'method_id':recipe['method_id'],'budget':budget,
            'evidence':str(path),'evidence_sha256':sha(path),'run_id':row['run_id'],'code_commit':row['code_commit'],
            'benchmark_identity':benchmark,'training_digest':row['training_digest'],'evaluation_digest':row['evaluation_digest'],
            'macro_f1':metrics['speaker_balanced_macro_f1'],'accuracy':metrics['accuracy'],'balanced_accuracy':metrics['balanced_accuracy'],
            'per_class_recall':metrics['per_class_recall'],'training':context['labeled'],'development':context['dev'],
            'estimator_parameters':recipe['estimator_parameters'],'checkpoint_overrides':recipe['feature_model_overrides'],
            'revision_pins':recipe['feature_revisions'],'feature_routing':recipe.get('feature_routing'),
            'feature_identities':row['feature_identities'],'source_classifier_rtf':recipe.get('source_classifier_rtf')}


def matched_delta(lower,upper):
    keys=('task','recipe_id','method_id','evaluation_digest','checkpoint_overrides','estimator_parameters','revision_pins','feature_identities','feature_routing')
    if any(lower[key]!=upper[key] for key in keys):raise ValueError('Cannot compare unmatched DEV recipes/populations')
    if set(lower['per_class_recall'])!=set(upper['per_class_recall']):raise ValueError('Matched per-label recall support differs')
    return {'task':lower['task'],'recipe_id':lower['recipe_id'],'method_id':lower['method_id'],
            'from':{'data_choice':lower['data_choice'],'budget':lower['budget'],'evidence':lower['evidence'],'evidence_sha256':lower['evidence_sha256']},
            'to':{'data_choice':upper['data_choice'],'budget':upper['budget'],'evidence':upper['evidence'],'evidence_sha256':upper['evidence_sha256']},
            'same_development_digest':lower['evaluation_digest'],'macro_f1_difference':upper['macro_f1']-lower['macro_f1'],
            'per_class_recall_difference':{label:upper['per_class_recall'][label]-lower['per_class_recall'][label] for label in lower['per_class_recall']},
            'interpretation':'Single-seed matched DEV point difference, not a CI/p-value/generalization effect.'}


def generate(index='results/checkpoints/label-budget-plans.json',augmentation='results/augmentation/9406cfd17fffa63f',output='results/development-growth'):
    sources={}
    def read(path,role):
        path=str(path);value=read_committed_json(path);sources[path]={'sha256':sha(path),'role':role};return value
    catalog=read(index,'committed cohort plan index');points=[];tasks={};budget_changes=[];choices={}
    for task,entry in catalog['tasks'].items():
        plan_path=Path(entry['full_label_plan']);plan=read(plan_path,'immutable full-label plan')
        state=read(plan_path.parent/'development-runs.json','completed DEV checkpoint')
        choice_path=plan_path.parent/'deployment-choice.json';choice=read(choice_path,'frozen DEV deployment choice')
        if state['plan_sha256']!=sha(plan_path) or choice['plan_sha256']!=sha(plan_path):raise ValueError('Plan/checkpoint/choice hash mismatch')
        local=[]
        for recipe in plan['recipes']:
            pair=[]
            for budget in (.8,1.):
                jobs=[j for j in state['jobs'] if j['recipe_id']==recipe['recipe_id'] and j['budget']==budget and j['status']=='completed']
                if len(jobs)!=1:raise ValueError('Exactly one committed completed DEV result per recipe/budget required')
                path=jobs[0]['evidence'];row=read(path,'actual DEV result');ctx=plan['variants'][str(budget)]
                if row['labels']!=plan['labels']:raise ValueError('DEV label order differs from frozen plan')
                p=point(row,path,recipe,task,ctx,budget,plan['benchmark_identity']);pair.append(p);local.append(p);points.append(p)
            budget_changes.append(matched_delta(*pair))
        if len({p['evaluation_digest'] for p in local})!=1:raise ValueError('FullDEV IDs differ within a cohort')
        for candidate in choice['candidates']:
            datum=next(p for p in local if p['recipe_id']==candidate['recipe_id'] and p['budget']==candidate['budget'])
            if datum['macro_f1']!=candidate['score'] or datum['evidence_sha256']!=candidate['evidence_sha256']:
                raise ValueError('Choice candidate differs from committed point evidence')
        selected=choice['selected'];picked=next(p for p in local if p['recipe_id']==selected['recipe_id'] and p['budget']==selected['budget'])
        if picked['macro_f1']!=selected['score'] or picked['evidence_sha256']!=selected['evidence_sha256']:raise ValueError('Frozen choice differs from actual DEV evidence')
        choices[task]={'choice_file':str(choice_path),'choice_sha256':sha(choice_path),'selected':selected,'selected_recipe':choice['selected_recipe'],
                       'rule':choice['rule'],'rule_not_recomputed':True,'candidates':[{'recipe_id':c['recipe_id'],'budget':c['budget'],'score':c['score'],
                           'estimated_inference_rtf':c['estimated_inference_rtf'],'cost_known':c['cost']['known'],'evidence':c['evidence'],'evidence_sha256':c['evidence_sha256']} for c in choice['candidates']]}
        tasks[task]={'plan_file':str(plan_path),'plan_sha256':sha(plan_path),'labels':plan['labels'],'recipes':plan['recipes'],'benchmark_track':plan['benchmark_track'],
                     'benchmark_identity':plan['benchmark_identity'],'screening':plan['screening'],'variants':plan['variants'],
                     'screening_caps':{'train_per_label':150,'development_per_label':50},'full_caps':{'train_per_label':10000,'development_per_label':10000},
                     'development_digest':local[0]['evaluation_digest']}
    aug=Path(augmentation);aug_plan=read(aug/'plan.json','immutable TRAIN-only comparison plan');aug_state=read(aug/'development-runs.json','completed augmented DEV checkpoint')
    final=read(aug/'final-deployment-choice.json','frozen nine-variant fine DEV choice')
    if aug_state['plan_sha256']!=sha(aug/'plan.json') or final['plan_sha256']!=sha(aug/'plan.json'):raise ValueError('Augmentation plan/checkpoint/choice mismatch')
    augmented_points=[];data_changes=[]
    for recipe in aug_plan['recipes']:
        jobs=[j for j in aug_state['jobs'] if j['recipe_id']==recipe['recipe_id'] and j['status']=='completed']
        if len(jobs)!=1:raise ValueError('Exactly one completed augmented1.0 DEV run per recipe required')
        path=jobs[0]['evidence'];row=read(path,'actual augmented DEV result')
        if row['labels']!=aug_plan['labels']:raise ValueError('Augmented DEV label order differs')
        p=point(row,path,recipe,'fine5',aug_plan['views']['augmented'],1.,aug_plan['augmented_benchmark_identity'],'augmented')
        baseline=next(p for p in points if p['task']=='fine5' and p['recipe_id']==recipe['recipe_id'] and p['budget']==1.)
        data_changes.append(matched_delta(baseline,p));augmented_points.append(p)
    all_points=points+augmented_points
    for candidate in final['candidates']:
        datum=next(p for p in all_points if p['task']=='fine5' and p['recipe_id']==candidate['recipe_id'] and p['budget']==candidate['budget'] and p['data_choice']==candidate['data_choice'])
        if datum['macro_f1']!=candidate['score'] or datum['evidence_sha256']!=candidate['evidence_sha256']:raise ValueError('Nine-variant choice candidate differs')
    selected=final['selected']
    match=next(p for p in all_points if p['task']=='fine5' and p['recipe_id']==selected['recipe_id'] and p['budget']==selected['budget'] and p['data_choice']==selected['data_choice'])
    if match['macro_f1']!=selected['score'] or match['evidence_sha256']!=selected['evidence_sha256']:raise ValueError('Final fine DEV choice differs from saved evidence')
    report={'schema':'dev-label-budget-data-growth-report-v1','created_at':utcnow(),'code_commit':revision(),'generator_sha256':sha(__file__),
            'sources':sources,'tasks':tasks,'points':all_points,'label_budget_differences':budget_changes,'training_data_differences':data_changes,
            'recorded_base_choices':choices,'recorded_final_fine_choice':{'choice_file':str(aug/'final-deployment-choice.json'),'choice_sha256':sha(aug/'final-deployment-choice.json'),'selected':selected,'rule':final['rule'],'rule_not_recomputed':True},
            'augmentation_views':aug_plan['views'],'actual_DEV_results':len(all_points),'test_records_read':False,'audio_or_artifacts_read':False,
            'new_method_count':0,'formal_intervals_or_pvalues':False,
            'limitations':['Single seed42/ten-second DEV comparisons; no test/generalization claim.','Adaptive two-stage DEV reuse for shortlist and budget/data choice; no formal CI/p-value.',
                           'Fine DEV has only13 account groups (2/3 per class), broad10, national18; source accounts are not verified unique people.',
                           'National screening used79 DEV clips, fullDEV114; changed cap/population is not a causal labeling gain.',
                           'Broad screening DEV82/full114 also differs; compare label budgets only within fullDEV.','Related sources, self-report and unknown overseas coverage remain; no30-target success claim.']}
    output=Path(output);output.mkdir(parents=True,exist_ok=True);write_json(output/'source-tables.json',report)
    score_rows=[];per_label=[];cost_rows=[]
    for p in all_points:
        score_rows.append({key:p[key] for key in ('task','data_choice','recipe_id','method_id','budget','macro_f1','accuracy','balanced_accuracy','benchmark_identity','training_digest','evaluation_digest','evidence','evidence_sha256')}
                         | {'training_clips':p['training']['clips'],'training_groups':p['training']['groups'],'training_audio_minutes_10s':p['training']['condition_audio_seconds']/60,
                            'dev_clips':p['development']['clips'],'dev_groups':p['development']['groups'],'parameters_json':json.dumps(p['estimator_parameters'],sort_keys=True),
                            'checkpoint_overrides_json':json.dumps(p['checkpoint_overrides'],sort_keys=True),'pins_json':json.dumps(p['revision_pins'],sort_keys=True)})
        for label,recall in p['per_class_recall'].items():
            support=p['training']['per_label'][label];dev=p['development']['per_label'][label]
            per_label.append({'task':p['task'],'data_choice':p['data_choice'],'recipe_id':p['recipe_id'],'method_id':p['method_id'],'budget':p['budget'],
                              'label':label,'saved_recall':recall,'train_clips':support['clips'],'train_groups':support['groups'],
                              'train_audio_seconds_10s':support['condition_audio_seconds'],'dev_clips':dev['clips'],'dev_groups':dev['groups'],
                              'evidence':p['evidence'],'evidence_sha256':p['evidence_sha256']})
    for task,value in tasks.items():
        for budget,variant in value['variants'].items():
            cost_rows.append({'task':task,'data_choice':'original','budget':budget,'labeled_clips':variant['labeled']['clips'],'labeled_groups':variant['labeled']['groups'],
                              'audio_minutes_10s':variant['labeled']['condition_audio_seconds']/60,'original_audio_minutes':variant['labeled']['original_audio_seconds']/60,
                              'dev_clips':variant['dev']['clips'],'dev_groups':variant['dev']['groups'],'plan':value['plan_file'],'plan_sha256':value['plan_sha256']})
    view=aug_plan['views']['augmented'];cost_rows.append({'task':'fine5','data_choice':'augmented','budget':1.,'labeled_clips':view['labeled']['clips'],'labeled_groups':view['labeled']['groups'],
              'audio_minutes_10s':view['labeled']['condition_audio_seconds']/60,'original_audio_minutes':view['labeled']['original_audio_seconds']/60,'dev_clips':view['dev']['clips'],'dev_groups':view['dev']['groups'],
              'plan':str(aug/'plan.json'),'plan_sha256':sha(aug/'plan.json')})
    for name,rows in (('dev-points.csv',score_rows),('per-label-recall.csv',per_label),('annotation-proxies.csv',cost_rows)):
        with (output/name).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    render(report,output);write_markdown(report,output);return report


def method_name(recipe):
    name=recipe['method_id'];override=recipe['feature_model_overrides'].get('whisper')
    return name+(' medium' if override=='openai/whisper-medium' else '')


def render(report,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'svg.fonttype':'none'})
    def save(fig,name):
        for ext in ('png','svg'):
            path=Path(output)/f'{name}.{ext}';fig.savefig(path,dpi=180,bbox_inches='tight')
            if ext=='svg':path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
        plt.close(fig)
    order=('national','broad2','fine5');titles={'national':'National varieties (primary)','broad2':'Two broad regional categories','fine5':'Five regional categories (exploratory)'}
    fig,axes=plt.subplots(1,3,figsize=(14,5.7),sharey=True)
    for axis,task in zip(axes,order):
        value=report['tasks'][task];choice=report['recorded_base_choices'][task]['selected']
        for i,recipe in enumerate(value['recipes']):
            pair=[next(p for p in report['points'] if p['task']==task and p['recipe_id']==recipe['recipe_id'] and p['budget']==b and p['data_choice']=='original') for b in (.8,1.)]
            axis.plot([i-.1,i+.1],[p['macro_f1'] for p in pair],color='#AAAAAA',lw=1)
            for x,p,color in ((i-.1,pair[0],'#2166AC'),(i+.1,pair[1],'#B35806')):
                selected=choice['recipe_id']==p['recipe_id'] and choice['budget']==p['budget']
                axis.plot(x,p['macro_f1'],'*' if selected else 'o',color=color,markersize=12 if selected else 7)
                axis.text(x,p['macro_f1']+(.025 if p['budget']==1. else -.055),f"{p['macro_f1']:.3f}",ha='center',fontsize=8.5)
        a,b=value['variants']['0.8'],value['variants']['1.0']
        axis.set(xticks=range(3),xticklabels=[method_name(r) for r in value['recipes']],ylim=(0,1.07),title=titles[task],
                 xlabel=f"Train clips/groups: {a['labeled']['clips']}/{a['labeled']['groups']} → {b['labeled']['clips']}/{b['labeled']['groups']}\nFullDEV: {b['dev']['clips']} clips / {b['dev']['groups']} groups")
        axis.grid(axis='y',alpha=.2);axis.set_axisbelow(True)
    axes[0].set_ylabel('Saved speaker-balanced macro-F1 (DEV)')
    fig.suptitle('More labeled training data: gains depend on cohort and fixed recipe',fontsize=15,weight='bold',y=.99)
    fig.legend(handles=[Line2D([],[],marker='o',ls='',color=c,label=l) for c,l in (('#2166AC','.8 grouped-label budget'),('#B35806','1.0 all training labels'))],loc='upper center',bbox_to_anchor=(.5,.93),ncol=2,frameon=False)
    fig.text(.5,.025,'DEV only • same fullDEV IDs within panel • seed42 / ten seconds • no CI, p-value or new method count\n★ = recorded frozen DEV choice under <.005 qualified inference-cost rule; panels are different populations, never pooled.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.15,1,.85));save(fig,'label-budget-dev')
    fig,axes=plt.subplots(1,2,figsize=(11.5,5.8))
    for recipe in report['tasks']['fine5']['recipes']:
        pair=[next(p for p in report['points'] if p['task']=='fine5' and p['recipe_id']==recipe['recipe_id'] and p['budget']==1. and p['data_choice']==d) for d in ('original','augmented')]
        axes[0].plot([0,1],[p['macro_f1'] for p in pair],'o-',label=recipe['method_id'])
        for x,p in enumerate(pair):
            offset={('D27',0):-15,('D36',0):9,('D38',0):9,('D27',1):9,('D36',1):-15,('D38',1):-15}[(recipe['method_id'],x)]
            axes[0].annotate(f"{p['macro_f1']:.3f}",(x,p['macro_f1']),xytext=(6 if x==0 else -6,offset),ha='left' if x==0 else 'right',textcoords='offset points',fontsize=9)
    axes[0].set(xticks=[0,1],xticklabels=['Original\n416 clips / 36 groups','TRAIN append\n442 clips / 50 groups'],ylim=(0,1.03),title='Matched fine DEV: labels 1.0 on both sides',ylabel='Saved speaker-balanced macro-F1');axes[0].legend(frameon=False);axes[0].grid(alpha=.2)
    a=report['augmentation_views']['original']['labeled'];b=report['augmentation_views']['augmented']['labeled']
    increases=[100*(b[k]/a[k]-1) for k in ('clips','groups','condition_audio_seconds')]
    axes[1].bar(['Clips','Account groups','Cropped audio'],increases,color=['#2166AC','#B35806','#4D9221'])
    raw=[f"{a['clips']}→{b['clips']}",f"{a['groups']}→{b['groups']}",f"{a['condition_audio_seconds']/60:.2f}→{b['condition_audio_seconds']/60:.2f} min"]
    for x,value in enumerate(increases):axes[1].text(x,value+1,f'{value:.1f}%\n{raw[x]}',ha='center',fontsize=9)
    axes[1].set(ylim=(0,50),ylabel='Additional annotation-effort proxy (%)',title='Only 14 accounts / 26 clips / 2.39 added minutes');axes[1].grid(axis='y',alpha=.2);axes[1].set_axisbelow(True)
    fig.suptitle('TRAIN-only append: matched full-label fine DEV evidence',fontsize=14,weight='bold',y=.98)
    fig.text(.5,.025,'Same 142 DEV clips / 13 account groups • no .8 mask reshuffle • labels are supplied source self-report\nAnnotation counts are proxies, not measured labor or money; adaptive DEV reuse and sparse held-out groups limit conclusions.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.14,1,.9));save(fig,'train-data-dev')
    fig,axes=plt.subplots(1,3,figsize=(14,6.3))
    short={'pt-BR':'Brazilian','pt-PT':'European','pt-BR-sao_paulo_state_self_report':'São Paulo state','pt-BR-south_self_report':'Southern self-report','pt-BR-interior_sp':'Interior SP','pt-BR-minas_gerais':'Mineiro','pt-BR-nordeste':'Nordestino','pt-BR-rio_janeiro':'Carioca','pt-BR-sao_paulo':'Paulistano'}
    for axis,task in zip(axes,order):
        value=report['tasks'][task];matrix=np.array([[next(d for d in report['label_budget_differences'] if d['task']==task and d['recipe_id']==recipe['recipe_id'])['per_class_recall_difference'][label] for recipe in value['recipes']] for label in value['labels']])
        image=axis.imshow(matrix,vmin=-1,vmax=1,cmap='RdBu',aspect='auto')
        axis.set(xticks=range(3),xticklabels=[method_name(r) for r in value['recipes']],yticks=range(len(value['labels'])),yticklabels=[short.get(label,label) for label in value['labels']],title=titles[task])
        for (i,j),val in np.ndenumerate(matrix):axis.text(j,i,f'{val:+.2f}',ha='center',va='center',color='black')
    fig.suptitle('Per-label recall changes on each identical fullDEV cohort',fontsize=14,weight='bold',y=.98)
    fig.text(.5,.025,'Recall, not per-label F1 • single seed / no significance test • fine labels have only 2/3 DEV account groups each\nExact DEV digests and per-label training clips/groups/audio are in the source tables.',ha='center',fontsize=9)
    fig.subplots_adjust(left=.09,right=.87,bottom=.17,top=.85,wspace=.85)
    color_axis=fig.add_axes([.915,.22,.015,.58])
    fig.colorbar(image,cax=color_axis,label='Saved recall difference: full labels 1.0 minus .8')
    save(fig,'per-label-dev')


def write_markdown(report,output):
    root=Path(output);final=report['recorded_final_fine_choice']['selected'];final_method=next(p['method_id'] for p in report['points'] if p['task']=='fine5' and p['recipe_id']==final['recipe_id'])
    lines=['# DEV-only training-label and data-growth evidence','',
        'More labels did not consistently improve saved DEV scores. This report preserves the already committed choices and never uses test outcomes. The 18 full-label and 3 TRAIN-append results are single-seed ten-second comparisons, not 21 new methods.','',
        '![Label budget comparisons](label-budget-dev.png)','','## Frozen DEV choices','',
        '| Cohort | Recorded choice | Label budget | Labeled clips / account groups | DEV macro-F1 |','|---|---|---:|---:|---:|']
    for task in ('national','broad2','fine5'):
        chosen=report['recorded_base_choices'][task];selected=chosen['selected'];cost=selected['annotation_cost_proxy']
        lines.append(f"| {task} | {chosen['selected_recipe']['method_id']} | {selected['budget']} | {cost['clips']} / {cost['groups']} | {selected['score']:.6f} |")
    lines+=['',f"The final nine-variant fine choice selected {final['data_choice']} data, {final_method}, budget {final['budget']} ({final['score']:.6f}). These are recorded validation choices under the original <.005 macro-F1 qualified uncached-inference-cost near-tie rule. Unknown cost cannot win a speed tie; identical-recipe budget costs use the same fixed head-cost estimate. The reporter verifies the evidence checksum but does not rerank candidates or recompute the choice.",'',
            '## Matched full-development points','',
            '| Cohort | Recipe | .8 F1 | 1.0 F1 | Difference 1.0−.8 | Shared DEV clips / groups |','|---|---|---:|---:|---:|---:|']
    for change in report['label_budget_differences']:
        points=[next(p for p in report['points'] if p['task']==change['task'] and p['recipe_id']==change['recipe_id'] and p['budget']==b and p['data_choice']=='original') for b in (.8,1.)]
        a,b=points;lines.append(f"| {a['task']} | {a['method_id']} | {a['macro_f1']:.6f} | {b['macro_f1']:.6f} | {change['macro_f1_difference']:+.6f} | {a['development']['clips']} / {a['development']['groups']} |")
    lines+=['','## Screening populations are not the fullDEV populations','']
    for task,value in report['tasks'].items():
        screen=value['screening'];full=value['variants']['0.8']
        lines.append(f"- {task}: screening caps 150/50 used {screen['labeled']['clips']} labeled train clips/{screen['labeled']['groups']} groups and {screen['dev']['clips']} DEV clips. Full caps 10000/10000 use {full['labeled']['clips']} labeled train clips/{full['labeled']['groups']} groups at .8 and {full['dev']['clips']} DEV clips/{full['dev']['groups']} groups. Added/removed DEV clips: {full['dev_vs_screening']['added_clips']}/{full['dev_vs_screening']['removed_clips']}.")
    lines+=['','National 79-screen to 114-fullDEV and broad 82-screen to 114-fullDEV changes must not be interpreted as causal gains from labels or methods. No unmatched screening quality scores are combined with these fullDEV points. Fine .8 has the same 327 train / 142 DEV IDs as its screen. Group budgets are not exact clip/audio fractions: for example broad .8 uses 246/272 available train clips while holding out six of 27 training accounts.','',
            '![Training-only data comparison](train-data-dev.png)','','## Matched TRAIN append: labels 1.0 only','',
            '| Fine recipe | Original 416 F1 | Augmented 442 F1 | Difference |','|---|---:|---:|---:|']
    for change in report['training_data_differences']:
        a=next(p for p in report['points'] if p['evidence']==change['from']['evidence']);b=next(p for p in report['points'] if p['evidence']==change['to']['evidence'])
        lines.append(f"| {a['method_id']} | {a['macro_f1']:.6f} | {b['macro_f1']:.6f} | {change['macro_f1_difference']:+.6f} |")
    lines+=['','Only 26 clips / 14 task-new accounts / 2.39 cropped minutes were appended. Original 657 record bytes/splits and full 142 DEV membership were preserved. This comparison holds all labels 1.0 on both sides; no .8 speaker-mask rerandomization changes which old accounts are known. The original .8 winner is a separate budget condition, not the control in the append table. All original 99 test examples are shared across views; no independent test population was created.','',
            '![Saved per-label recall changes](per-label-dev.png)','','Per-label values are saved recall, not invented per-label F1. [Per-label CSV](per-label-recall.csv) includes each label’s training clips/groups/audio and DEV support, with every source evidence SHA. [Annotation proxy CSV](annotation-proxies.csv) gives clips, account groups and original/cropped audio. These are existing-source annotation-effort proxies, not measured annotator labor, spending or genuinely new human labels.','',
            '## Limits and reproducibility','',
            'Selection reused DEV in two adaptive stages: shortlist screening, then label-budget/data-view decisions. Fine DEV has only 13 accounts (two/three per label), broad 10 and national 18. No formal CI, p-value, causal/generalization effect, new method count or accuracy claim for overseas/unsupported targets follows. Source labels remain self-report; account groups are not verified independent people. Related data and differing label resolution prevent pooling cohort scores. Canonical test outcomes are deliberately absent.','',
            'Each point is backed by its committed run JSON and SHA-256 in [DEV CSV](dev-points.csv) and [complete source tables](source-tables.json). The JSON also preserves every original choice/cost qualification, recipe/pin/routing and exact training/evaluation digest. No audio, model artifact, English/reference file, private ID index or test result was read. Source paths and hashes are the reproducibility boundary.','',
            '```sh','PYTHONPATH=src .venv/bin/python -m ptdialect.development_growth_report','```']
    (root/'README.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--index',default='results/checkpoints/label-budget-plans.json');parser.add_argument('--augmentation',default='results/augmentation/9406cfd17fffa63f');parser.add_argument('--output',default='results/development-growth');args=parser.parse_args();report=generate(args.index,args.augmentation,args.output);print(json.dumps({'actual_DEV_results':report['actual_DEV_results'],'test_records_read':False,'output':args.output}))
