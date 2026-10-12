"""Model-free final-test evidence report; validation-frozen winners never change."""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

from .io import digest,read_committed_json,utcnow,write_json,revision
from .full_label_study import sha

SEEDS=(17,42,73)
SCORE_NAMES=('closed_f1','closed_accuracy','deployed_f1','deployed_accuracy','coverage','accepted_only_accuracy')


def resolve_selections(paths):
    resolved=[];sources=[];seen=set()
    def visit(path,parent=None):
        path=str(Path(path))
        if path in seen:return
        seen.add(path);value=read_committed_json(path);sources.append({'path':path,'sha256':sha(path),'schema':value.get('schema','original-primary-selection')})
        if value.get('finalists') and value.get('test_recipe'):
            if value.get('validation_winner') not in value['finalists']:raise ValueError('Freeze lacks an explicit validation winner')
            resolved.append({'path':path,'sha256':sha(path),'selection':value,'parent_choice':parent})
        elif value.get('both_budget_test_freezes'):
            for child in value['both_budget_test_freezes']:visit(child,path)
        elif value.get('test_selection'):visit(value['test_selection'],path)
        else:raise ValueError('Expected a committed primary/deployment/augmentation selection object')
    for path in paths:visit(path)
    return resolved,sources


def template(freeze,method,duration):
    value=freeze['selection'];recipe=value['test_recipe']
    return {'selection_sha256':freeze['sha256'],'benchmark_identity':value['benchmark_identity'],'method_id':method,'duration':duration,
            'labeled_fraction':recipe['labeled_fraction'],'maximum_per_label_train':recipe['maximum_per_label_train'],
            'maximum_per_label_test':recipe['maximum_per_label_test'],'estimator_parameters':value.get('selected_estimator_parameters',{}).get(method,{}),
            'feature_model_overrides':value.get('selected_feature_model_overrides',{}).get(method,{}),
            'feature_revisions':value.get('selected_feature_revisions',{}).get(method,{}),
            'feature_routing':value.get('selected_feature_routing',{}).get(method),
            'selected_helper_sha256':value.get('selected_feature_override_helper_sha256',{}).get(method)}


def prediction_support(row):
    predictions=row.get('predictions')
    if predictions is None:return {'status':'prediction-ID validation unavailable','clips':row.get('evaluation_clips'),'groups':row.get('metrics',{}).get('speakers')}
    ids=[p['id_hash'] for p in predictions];groups={p['speaker_hash'] for p in predictions}
    if len(ids)!=len(set(ids)) or len(ids)!=row['evaluation_clips']:raise ValueError('Canonical prediction IDs are duplicate/inconsistent with evaluation count')
    if row.get('metrics',{}).get('speakers')!=len(groups):raise ValueError('Canonical contributor count differs from prediction IDs')
    refs=defaultdict(set)
    for p in predictions:
        if p['reference'] not in row['labels']:raise ValueError('Prediction reference outside frozen label order')
        refs[p['speaker_hash']].add(p['reference'])
    if any(len(values)!=1 for values in refs.values()):raise ValueError('A contributor has inconsistent reference labels')
    return {'status':'hashed IDs checked','clips':len(ids),'groups':len(groups),'sorted_prediction_hash_digest':digest(sorted(ids)),
            'per_label_groups':{label:sum(next(iter(values))==label for values in refs.values()) for label in row['labels']}}


def validate_row(row,freeze):
    value=freeze['selection'];method=row['method_id'];duration=row['condition_seconds'];expected=template(freeze,method,duration)
    actual_pins={i['model_id']:i['revision'] for i in row.get('feature_identities',[]) if 'model_id' in i}
    if (row.get('evaluation_split')!='test' or row.get('status')!='completed' or row.get('selection_freeze')!=value
            or method not in value['finalists'] or row.get('seed') not in value['test_recipe']['seeds']
            or duration not in value['test_recipe']['duration_seconds'] or row.get('benchmark_identity')!=value['benchmark_identity']
            or row.get('labeled_fraction')!=expected['labeled_fraction'] or row.get('estimator_parameters',{})!=expected['estimator_parameters']
            or row.get('feature_model_overrides',{})!=expected['feature_model_overrides'] or actual_pins!=expected['feature_revisions']
            or (expected['selected_helper_sha256'] and row.get('feature_override_helper_sha256')!=expected['selected_helper_sha256'])
            or (method=='D38' and row.get('feature_routing')!=expected['feature_routing'])):
        raise ValueError('Completed canonical test record differs from its exact committed freeze')
    checksum=row.get('model_artifact_sha256')
    if not isinstance(checksum,str) or len(checksum)!=64 or any(c not in '0123456789abcdef' for c in checksum):
        raise ValueError('Canonical tested artifact checksum metadata missing; no artifact file is opened')
    if not row.get('training_digest') or not row.get('evaluation_digest') or not row.get('labels'):
        raise ValueError('Canonical training/evaluation identity metadata missing')
    prediction_support(row)
    return expected


def numeric(value):
    if value is None:return None
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not -1e-9<=value<=1+1e-9:
        raise ValueError('Saved metric must be finite probability or explicit null')
    return float(value)


def saved_scores(row):
    closed=row.get('closed_set_metrics') or row.get('metrics') or {};deployed=row.get('deployed_metrics')
    return {'closed_f1':numeric(closed.get('speaker_balanced_macro_f1')),'closed_accuracy':numeric(closed.get('accuracy')),
            'deployed_f1':numeric(deployed.get('speaker_balanced_macro_f1')) if deployed else None,
            'deployed_accuracy':numeric(deployed.get('accuracy')) if deployed else None,
            'coverage':numeric(deployed.get('coverage')) if deployed else None,
            'accepted_only_accuracy':numeric(deployed.get('accepted_only_accuracy')) if deployed else None}


def validate_confusions(row):
    labels=row['labels'];closed=(row.get('closed_set_metrics') or row.get('metrics') or {}).get('confusion_matrix')
    deployed=row.get('deployed_metrics') or {};matrix=deployed.get('confusion_matrix_with_abstention')
    for value,width in ((closed,len(labels)),(matrix,len(labels)+1)):
        if value is not None and (not isinstance(value,list) or len(value)!=len(labels)
                or any(not isinstance(line,list) or len(line)!=width for line in value)
                or any(not isinstance(x,(int,float)) or not math.isfinite(x) or x<0 for line in value for x in line)):
            raise ValueError('Saved confusion dimensions/weights are invalid')
    if matrix is not None and deployed.get('confusion_prediction_labels')!=[*labels,'__abstain__']:
        raise ValueError('Saved deployment confusion must preserve the explicit abstain column')


def interval(value):
    if value is None:return {'status':'unmeasured','value':None}
    if (value.get('resamples')!=1000 or value.get('unit')!='speaker' or not value.get('stratified_by_reference_label')
            or not 0<=float(value.get('low',-1))<=float(value.get('high',2))<=1):
        return {'status':'not a validated saved1000-group interval','value':None}
    return {'status':'saved1000-group percentile interval','value':value}


def population_context(freeze,plans):
    value=freeze['selection'];matches=[]
    for source in plans:
        plan=source['plan']
        if (plan.get('selection_sha256')==freeze['sha256'] or value.get('full_development_plan_sha256')==source['sha256']
                or value.get('augmentation_plan_sha256')==source['sha256']):
            matches.append({'path':source['path'],'sha256':source['sha256'],'screening':plan.get('screening'),
                            'full_label_variant':plan.get('variants',{}).get(str(value['test_recipe']['labeled_fraction'])),
                            'screening_caps':{'train_per_label':150,'dev_per_label':50} if plan.get('schema')=='full-label-plan-v1' else None,
                            'augmentation_views':plan.get('views')})
    return {'screening_full_population_plans':matches,'status':'committed population metadata attached' if matches else 'population comparison unavailable; no dataset files opened',
            'test_training_cap':value['test_recipe']['maximum_per_label_train'],'test_evaluation_cap':value['test_recipe']['maximum_per_label_test'],
            'data_choice':value.get('training_data_choice','original or unspecified; use benchmark identity'),
            'rule':'Do not attribute unmatched screening-vs-test population differences to a method or label-budget gain.'}


def scientific_payload(row):
    fields=('training_digest','evaluation_digest','labels','feature_identities','feature_routing','feature_override_helper_sha256',
            'metrics','closed_set_metrics','deployed_metrics','temperature','abstention_threshold','confidence_interval','deployed_confidence_interval','predictions')
    return digest({field:row.get(field) for field in fields})


def actual_recipe(row):
    fields=('benchmark_identity','method_id','seed','condition_seconds','training_digest','evaluation_digest','labels',
            'labeled_fraction','unlabeled_pool_clips','estimator_parameters','feature_model_overrides','feature_identities','feature_routing')
    return digest({field:row.get(field) for field in fields})


def build_report(freezes,runs,checkpoints=(),plans=()):
    groups=[];by_key={};signature_to_freeze=defaultdict(list)
    for freeze in freezes:
        value=freeze['selection'];recipe=value['test_recipe']
        if set(recipe['seeds'])!=set(SEEDS):raise ValueError('Final stability report requires the declared17/42/73 seed design')
        signature_to_freeze[digest(value)].append(freeze)
        unavailable={}
        for checkpoint in checkpoints:
            state=checkpoint['state']
            if state.get('selection_sha256')==freeze['sha256']:
                for row in state.get('unavailable_conditions',[]):unavailable[row['requested_seconds']]=row
        for duration in recipe['duration_seconds']:
            for method in value['finalists']:
                key=digest(template(freeze,method,duration))
                group={'group_id':key,'selection_file':freeze['path'],'selection_sha256':freeze['sha256'],'benchmark_identity':value['benchmark_identity'],
                       'benchmark_track':value.get('benchmark_track','unspecified'),'template':template(freeze,method,duration),
                       'validation_winner':value['validation_winner'],'is_frozen_validation_winner':method==value['validation_winner'],
                       'population_context':population_context(freeze,plans),'unavailable_condition':unavailable.get(duration),
                       'attempts':{str(seed):[] for seed in SEEDS},'seeds':{}}
                groups.append(group);by_key[key]=group
    unattributed=[];ignored=[]
    for evidence in runs:
        row=evidence['record']
        if row.get('synthetic') or row.get('evaluation_split')!='test':continue
        matching=signature_to_freeze.get(digest(row.get('selection_freeze')),[])
        if not matching:
            target=ignored if row.get('status')=='completed' else unattributed
            target.append({'path':evidence['path'],'run_id':row.get('run_id'),'status':row.get('status'),'reason':'No exact supplied committed freeze; metrics not used'})
            continue
        for freeze in matching:
            value=freeze['selection']
            if row.get('method_id') not in value['finalists'] or row.get('condition_seconds') not in value['test_recipe']['duration_seconds'] or row.get('seed') not in SEEDS:
                raise ValueError('Test record outside exact frozen method/seed/duration grid')
            key=digest(template(freeze,row['method_id'],row['condition_seconds']));group=by_key[key]
            if row.get('status')=='completed':validate_row(row,freeze)
            group['attempts'][str(row['seed'])].append(evidence)
    duplicates=defaultdict(list);artifacts=defaultdict(list);populations=defaultdict(list)
    for group in groups:
        canonical=[]
        for seed in SEEDS:
            attempts=group['attempts'][str(seed)];done=[r for r in attempts if r['record'].get('status')=='completed']
            failed=[{'path':r['path'],'status':r['record'].get('status'),'error_type':r['record'].get('error_type')} for r in attempts if r['record'].get('status')!='completed']
            if not done:
                failure_statuses={r['status'] for r in failed}
                status='unavailable' if group['unavailable_condition'] else ((next(iter(failure_statuses)) if len(failure_statuses)==1 else 'multiple_noncompleted_statuses') if failed else 'missing')
                group['seeds'][str(seed)]={'status':status,'scores':{name:None for name in SCORE_NAMES},'noncompleted_attempts':failed};continue
            if group['unavailable_condition']:raise ValueError('A condition has both completed evidence and recorded natural-data unavailability')
            if len({scientific_payload(r['record']) for r in done})!=1:raise ValueError('Conflicting completed attempts in one frozen seed cell; never select by test score')
            chosen=sorted(done,key=lambda r:(r['record'].get('started_at',''),r['record']['run_id']))[0];row=chosen['record'];canonical.append(row)
            support=prediction_support(row);validate_confusions(row)
            saved={'status':'completed','evidence':[r['path'] for r in done],'scores':saved_scores(row),
                   'training_digest':row['training_digest'],'evaluation_digest':row['evaluation_digest'],'training_clips':row.get('training_clips'),
                   'training_groups':row.get('training_speakers'),'unlabeled_pool_clips':row.get('unlabeled_pool_clips'),'support':support,
                   'labels':row['labels'],'label_levels':row.get('label_levels',[]),'calibration_status':row.get('confidence_status','unknown'),
                   'calibration_note':row.get('calibration_note','not supplied; do not infer calibration guarantees'),
                   'temperature':row.get('temperature'),'abstention_threshold':row.get('abstention_threshold'),
                   'closed_interval':interval(row.get('confidence_interval')),'deployed_interval':interval(row.get('deployed_confidence_interval')),
                   'closed_confusion_matrix':(row.get('closed_set_metrics') or row.get('metrics') or {}).get('confusion_matrix'),
                   'deployed_confusion_matrix':(row.get('deployed_metrics') or {}).get('confusion_matrix_with_abstention'),
                   'deployed_prediction_labels':(row.get('deployed_metrics') or {}).get('confusion_prediction_labels'),
                   'model_artifact_sha256':row.get('model_artifact_sha256'),'actual_code_commit':row.get('code_commit'),
                   'duplicate_completed_attempt_count':len(done),'noncompleted_attempts':failed}
            group['seeds'][str(seed)]=saved
            footprint={'group_id':group['group_id'],'selection_file':group['selection_file'],'seed':seed,'evidence':chosen['path']}
            duplicates[actual_recipe(row)].append(footprint)
            if row.get('model_artifact_sha256'):artifacts[row['model_artifact_sha256']].append(footprint)
            populations[digest({'labels':row['labels'],'evaluation_digest':row['evaluation_digest']})].append(footprint)
        if canonical:
            fields=('evaluation_digest','labels','feature_identities','feature_routing','feature_override_helper_sha256')
            if any(any(row.get(field)!=canonical[0].get(field) for field in fields) for row in canonical[1:]):
                raise ValueError('Inconsistent test IDs/labels/source identities across seeds of one frozen group')
            hashes=[prediction_support(row).get('sorted_prediction_hash_digest') for row in canonical]
            if len({h for h in hashes if h})>1:raise ValueError('Inconsistent hashed test membership across seeds')
        complete=all(group['seeds'][str(seed)]['status']=='completed' for seed in SEEDS)
        group['three_seed_stability']={'status':'complete' if complete else 'incomplete','unit':'seed variation on shared test population; not independent SE/CI','scores':{}}
        for metric in SCORE_NAMES:
            values=[group['seeds'][str(seed)]['scores'][metric] for seed in SEEDS]
            group['three_seed_stability']['scores'][metric]=({'mean':sum(values)/3,'min':min(values),'max':max(values)} if complete and all(value is not None for value in values) else {'mean':None,'min':None,'max':None})
        del group['attempts']
    return {'schema':'frozen-final-detector-report-v1','groups':groups,'unattributed_test_failures':unattributed,'ignored_unfrozen_completed':ignored,
            'duplicate_actual_recipes_across_freezes':[{'signature':key,'occurrences':rows,'independent_replication':False} for key,rows in duplicates.items() if len({r['selection_file'] for r in rows})>1],
            'exact_artifacts_reused_across_groups':[{'artifact_sha256':key,'occurrences':rows,'independent_replication':False} for key,rows in artifacts.items() if len({r['group_id'] for r in rows})>1],
            'shared_test_populations':[{'population_signature':key,'occurrences':rows,'independent_population':False} for key,rows in populations.items() if len({r['group_id'] for r in rows})>1],
            'selection_rule':'Validation-frozen winners retained verbatim; no sorting/reranking by test score.',
            'limitations':['Source accounts are grouping proxies, not verified unique people.','Closed-set/deployed scores do not establish unknown-dialect or worldwide30-target coverage.',
                           'Stored calibration reuses development speakers and gives no new-community correctness guarantee.','Seeds/durations/budgets/augmented views often reuse test examples; do not pool them as independent replications.']}


def render(report,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none'})
    output=Path(output)
    def save(fig,path):
        for ext in ('png','svg'):
            target=path.with_suffix('.'+ext);fig.savefig(target,dpi=180,bbox_inches='tight')
            if ext=='svg':target.write_text('\n'.join(line.rstrip() for line in target.read_text().splitlines())+'\n')
        plt.close(fig)
    by=defaultdict(list)
    for group in report['groups']:by[group['selection_sha256'],group['template']['duration']].append(group)
    for (freeze_sha,duration),groups in by.items():
        folder=output/freeze_sha[:16];folder.mkdir(parents=True,exist_ok=True)
        names=[g['template']['method_id']+(' ★' if g['is_frozen_validation_winner'] else '') for g in groups]
        unavailable=all(g['unavailable_condition'] is not None for g in groups)
        unavailable_text=f'Unavailable: insufficient natural {duration}s audio'
        fig,axes=plt.subplots(1,2,figsize=(10,4.8))
        for axis,metrics,title in zip(axes,(('closed_f1','deployed_f1'),('closed_accuracy','deployed_accuracy')),('Seed42 macro-F1','Seed42 all-reference accuracy')):
            for i,group in enumerate(groups):
                pair=[group['seeds']['42']['scores'][key] for key in metrics]
                if all(value is not None for value in pair):axis.plot([i-.08,i+.08],pair,color='#BBBBBB',lw=1,zorder=0)
            for keys,offset,color,label in ((metrics[0],-.08,'#2166AC','Closed set'),(metrics[1],.08,'#B35806','Fixed threshold')):
                for i,group in enumerate(groups):
                    seed=group['seeds']['42'];value=seed['scores'][keys]
                    if value is None:
                        if not unavailable:axis.text(i+offset,.04,seed['status'] if seed['status']!='completed' else 'unmeasured',rotation=90,ha='center',va='bottom',fontsize=8)
                        continue
                    axis.plot(i+offset,value,'o',color=color,label=label if i==0 else None)
                    ci=seed.get('closed_interval' if keys.startswith('closed') else 'deployed_interval',{}).get('value')
                    if keys.endswith('_f1') and ci:axis.vlines(i+offset,ci['low'],ci['high'],color=color,lw=2)
            axis.set(xticks=range(len(groups)),xticklabels=names,ylim=(-.025,1.03),title=title);axis.grid(axis='y',alpha=.2)
            if unavailable:axis.text(.5,.5,unavailable_text,ha='center',va='center',transform=axis.transAxes,fontsize=10)
        from matplotlib.lines import Line2D
        handles=[Line2D([],[],marker='o',linestyle='',color=color,label=label) for color,label in (('#2166AC','Closed set'),('#B35806','Fixed threshold'))]
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.91),ncol=2,frameon=False)
        context=groups[0];fig.suptitle(f"Frozen selection {freeze_sha[:8]} • {duration}s • budget {context['template']['labeled_fraction']} • {context['benchmark_track']}",fontsize=12,y=.99)
        fig.text(.5,.025,'★ = validation-frozen winner, not test-selected • F1 intervals: saved 1000-group bootstrap.\nAbstentions count as errors; missing/unavailable is not zero. Separate budget/data population.\nAccount proxies and DEV-reused calibration limit generalization.',ha='center',fontsize=8.5)
        fig.tight_layout(rect=(0,.12,1,.82));save(fig,folder/f'seed42-{duration}s')
        fig,axes=plt.subplots(1,2,figsize=(10,4.7),sharey=True)
        for axis,metric,title in zip(axes,('closed_f1','deployed_f1'),('Closed-set macro-F1','Fixed-threshold macro-F1')):
            for group,name in zip(groups,names):
                values=[group['seeds'][str(seed)]['scores'][metric] for seed in SEEDS]
                if any(v is not None for v in values):axis.plot(SEEDS,[np.nan if v is None else v for v in values],'o-',label=name)
            axis.set(xticks=SEEDS,ylim=(-.025,1.03),title=title,xlabel='Training seed');axis.grid(alpha=.2)
            if unavailable:axis.text(.5,.5,unavailable_text,ha='center',va='center',transform=axis.transAxes,fontsize=10)
            elif not any(g['seeds'][str(seed)]['scores'][metric] is not None for g in groups for seed in SEEDS):
                axis.text(.5,.5,'No measured scores for this metric',ha='center',va='center',transform=axis.transAxes)
        handles,labels=axes[0].get_legend_handles_labels()
        if handles:fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.9),ncol=min(3,len(groups)),frameon=False)
        fig.suptitle(f'Seed stability on shared test data • {freeze_sha[:8]} • {duration}s',fontsize=12,y=.99)
        fig.text(.5,.025,'Three seeds are not independent test populations; mean/min/max appear only for a complete 17/42/73 grid.\nNo independent SE, pooled CI or cross-cohort average is computed.',ha='center',fontsize=8.5)
        fig.tight_layout(rect=(0,.12,1,.82));save(fig,folder/f'seed-stability-{duration}s')
        winner=next(g for g in groups if g['is_frozen_validation_winner']);seed=winner['seeds']['42'];matrix=seed.get('deployed_confusion_matrix')
        fig,axis=plt.subplots(figsize=(max(8,1.1*len(seed.get('labels',[]))),5.8))
        if matrix is None:axis.text(.5,.5,unavailable_text+'\nNo confusion or abstain counts are invented.' if unavailable else 'Frozen winner seed42 deployment confusion unavailable\nNo abstain counts are invented.',ha='center',va='center',transform=axis.transAxes);axis.axis('off')
        else:
            matrix=np.asarray(matrix,float);labels=seed['labels'];columns=seed.get('deployed_prediction_labels')
            if matrix.shape!=(len(labels),len(labels)+1) or columns!=[*labels,'__abstain__']:raise ValueError('Saved deployed confusion lacks exact abstain column')
            normalized=matrix/np.maximum(matrix.sum(axis=1,keepdims=True),1e-15);image=axis.imshow(normalized,vmin=0,vmax=1,cmap='Blues');fig.colorbar(image,ax=axis,shrink=.75,pad=.035)
            axis.set(xticks=range(len(columns)),xticklabels=[*labels,'Abstain'],yticks=range(len(labels)),yticklabels=labels,xlabel='Fixed-policy prediction',ylabel='Reference')
            plt.setp(axis.get_xticklabels(),rotation=25,ha='right')
            for (i,j),value in np.ndenumerate(normalized):axis.text(j,i,f'{value:.2f}',ha='center',va='center',color='white' if value>.6 else 'black')
        fig.suptitle(f"Frozen winner {winner['validation_winner']} • seed42/{duration}s\n"+('Confusion unavailable; no evaluated audio' if unavailable else 'Row-normalized account-weighted confusion'),fontsize=12,y=.98)
        fig.tight_layout(rect=(0,0,1,.88));save(fig,folder/f'frozen-winner-confusion-{duration}s')


def generate(selection_paths,*,plans=(),checkpoints=(),output='results/final-detectors'):
    freezes,sources=resolve_selections(selection_paths);runs=[];skipped=[]
    for path in sorted(Path('results/experiments').glob('D*/D*-test-*.json')):
        try:record=read_committed_json(path)
        except ValueError:skipped.append(str(path));continue
        runs.append({'path':str(path),'sha256':sha(path),'record':record})
    plan_inputs=[{'path':str(path),'sha256':sha(path),'plan':read_committed_json(path)} for path in plans]
    checkpoint_inputs=[{'path':str(path),'sha256':sha(path),'state':read_committed_json(path)} for path in checkpoints]
    report=build_report(freezes,runs,checkpoint_inputs,plan_inputs)
    report.update(created_at=utcnow(),code_commit=revision(),source_sha256=sha(__file__),protocol_sha256=sha('docs/methods/final-detector-report-protocol.md'),
                  selection_sources=sources,canonical_test_sources=[{'path':r['path'],'sha256':r['sha256']} for r in runs],
                  plan_sources=[{'path':p['path'],'sha256':p['sha256']} for p in plan_inputs],checkpoint_sources=[{'path':p['path'],'sha256':p['sha256']} for p in checkpoint_inputs],
                  uncommitted_test_files_skipped=skipped,audio_or_models_opened=False,english_or_reference_files_opened=False,test_predictions_generated=False)
    output=Path(output);output.mkdir(parents=True,exist_ok=True);write_json(output/'source-tables.json',report)
    rows=[];stability=[]
    for g in report['groups']:
        for seed in SEEDS:
            s=g['seeds'][str(seed)];rows.append({'group_id':g['group_id'],'selection_file':g['selection_file'],'benchmark_identity':g['benchmark_identity'],
                'method':g['template']['method_id'],'validation_winner':g['validation_winner'],'duration':g['template']['duration'],'budget':g['template']['labeled_fraction'],
                'seed':seed,'status':s['status'],**s['scores'],
                'estimator_parameters_json':json.dumps(g['template']['estimator_parameters'],sort_keys=True),
                'checkpoint_overrides_json':json.dumps(g['template']['feature_model_overrides'],sort_keys=True),
                'revision_pins_json':json.dumps(g['template']['feature_revisions'],sort_keys=True),
                'routing_digest':digest(g['template']['feature_routing']),
                'train_cap':g['template']['maximum_per_label_train'],'eval_cap':g['template']['maximum_per_label_test'],
                'data_choice':g['population_context']['data_choice'],
                'unavailable_reason':(g['unavailable_condition'] or {}).get('reason'),
                'noncompleted_statuses':','.join(sorted({r['status'] for r in s.get('noncompleted_attempts',[])})),
                'training_clips':s.get('training_clips'),'training_groups':s.get('training_groups'),
                'evaluation_clips':s.get('support',{}).get('clips'),'evaluation_groups':s.get('support',{}).get('groups'),
                'training_digest':s.get('training_digest'),'evaluation_digest':s.get('evaluation_digest'),'calibration_status':s.get('calibration_status'),
                'stored_temperature':(s.get('temperature') or {}).get('T'),'fixed_threshold':(s.get('abstention_threshold') or {}).get('threshold'),
                'closed_ci_low':((s.get('closed_interval') or {}).get('value') or {}).get('low'),
                'closed_ci_high':((s.get('closed_interval') or {}).get('value') or {}).get('high'),
                'deployed_ci_low':((s.get('deployed_interval') or {}).get('value') or {}).get('low'),
                'deployed_ci_high':((s.get('deployed_interval') or {}).get('value') or {}).get('high')})
        for metric,values in g['three_seed_stability']['scores'].items():stability.append({'group_id':g['group_id'],'method':g['template']['method_id'],'duration':g['template']['duration'],
             'budget':g['template']['labeled_fraction'],'status':g['three_seed_stability']['status'],'metric':metric,**values,'interpretation':'seed stability on shared test data; no independent SE/CI'})
    for name,table in (('seed-metrics.csv',rows),('seed-stability.csv',stability)):
        with (output/name).open('w',newline='') as stream:
            if table:writer=csv.DictWriter(stream,fieldnames=list(table[0]),lineterminator='\n');writer.writeheader();writer.writerows(table)
    render(report,output)
    lines=['# Frozen final detector evidence','','Validation-frozen winners are retained; this report never selects from test scores. Each freeze/benchmark/duration/budget is separate. Missing, failed and unavailable conditions are not zero.','',
           'See [JSON source tables](source-tables.json), [per-seed CSV](seed-metrics.csv), [stability CSV](seed-stability.csv). Three-seed means/min/max are stability on shared examples, not independent uncertainty. Existing seed42 bootstrap intervals are conditional on held-out account sampling.','']
    for g in report['groups']:
        s=g['seeds']['42'];lines.append(f"- `{g['selection_file']}` / {g['template']['method_id']} / {g['template']['duration']}s / budget{g['template']['labeled_fraction']}: seed42 {s['status']}; frozen winner `{g['validation_winner']}`; three-seed {g['three_seed_stability']['status']}.")
    lines+=['','## Screening and full-population provenance','']
    seen_context=set()
    for g in report['groups']:
        if g['selection_sha256'] in seen_context:continue
        seen_context.add(g['selection_sha256']);context=g['population_context']
        lines.append(f"- `{g['selection_file']}`: training cap{context['test_training_cap']}, test cap{context['test_evaluation_cap']}; {context['status']}.")
        for plan in context['screening_full_population_plans']:
            screen=plan.get('screening');full=plan.get('full_label_variant');views=plan.get('augmentation_views')
            if screen and full:
                lines.append(f"  Screening labeled train {screen['labeled']['clips']}clips/{screen['labeled']['groups']}groups, dev{screen['dev']['clips']}clips; full planned budget train{full['labeled']['clips']}clips/{full['labeled']['groups']}groups, dev{full['dev']['clips']}clips. These are population/cap facts, not a matched screening-to-test score comparison.")
            if views:
                lines.append(f"  Original full-label train{views['original']['labeled']['clips']}clips/{views['original']['labeled']['groups']}groups; augmented train{views['augmented']['labeled']['clips']}clips/{views['augmented']['labeled']['groups']}groups; same dev{views['original']['dev']['clips']}clips. Held-out test examples are shared.")
    lines+=['','## Missing, failed and unavailable conditions','']
    for g in report['groups']:
        if g['unavailable_condition']:
            condition=g['unavailable_condition'];lines.append(f"- `{g['selection_file']}` {g['template']['duration']}s: unavailable — {condition.get('reason','recorded unavailable')}; maximum natural clip {condition.get('maximum_test_clip_seconds','unknown')}s.")
    lines+=['','Duplicate actual recipes across freezes: '+str(len(report['duplicate_actual_recipes_across_freezes']))+'. These are not independent replications.','',*report['limitations']]
    (output/'README.md').write_text('\n'.join(lines)+'\n');return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--selections',nargs='+',required=True);parser.add_argument('--plans',nargs='*',default=[]);parser.add_argument('--checkpoints',nargs='*',default=[]);parser.add_argument('--output',default='results/final-detectors');args=parser.parse_args();generate(args.selections,plans=args.plans,checkpoints=args.checkpoints,output=args.output)
