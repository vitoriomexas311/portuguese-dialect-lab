"""Matched original/augmented full-label development; never executes tests."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

from .benchmark import benchmark_identity,validate_isolation
from .io import digest,read_committed_json,read_jsonl,revision,utcnow,write_json
from .full_label_study import (BUDGETS,_commit,choose_candidate,ensure_no_test_runs,execution_scope,
                               local_path,populations,sha,support,validate_plan as validate_base,validate_result)


def matched_views(original,augmented,labels):
    if augmented[:len(original)]!=original or any(r['split']!='train' for r in augmented[len(original):]):
        raise ValueError('Augmentation must preserve original prefix and append TRAIN only')
    validate_isolation(original);validate_isolation(augmented)
    views={}
    for name,rows in (('original',original),('augmented',augmented)):
        labeled,pool,dev=populations(rows,labels,1.)
        if pool:raise ValueError('Both data views must use full labels1.0')
        views[name]={'labeled':support(labeled),'pool':support(pool),'dev':support(dev)}
    if views['original']['dev']!=views['augmented']['dev']:raise ValueError('Matched full-development rows/order differ')
    return views


def plan(base_plan_file,*,augmentation_evidence='results/data/cv22-trainplus-v1.json',
         augmented_manifest='.artifacts/data/benchmark-regional-cv22-trainplus-v1.jsonl',output_root='results/augmentation'):
    base=validate_base(base_plan_file);evidence=read_committed_json(augmentation_evidence)
    if (base['benchmark_identity']!=evidence['original_benchmark_identity'] or not evidence['original_657_byte_prefix_preserved']
            or evidence['comparison_label_fraction']!=1. or evidence['quality_scored']):
        raise ValueError('Committed augmentation construction evidence differs from original task/protocol')
    original_path=Path(base['manifest']);augmented_path=Path(augmented_manifest)
    if sha(augmented_path)!=evidence['verification']['output_sha256'] or sha(original_path)!=evidence['verification']['original_prefix_sha256']:
        raise ValueError('Original/augmented file hash changed')
    prefix=original_path.read_bytes()
    if augmented_path.read_bytes()[:len(prefix)]!=prefix:raise ValueError('Original byte prefix changed')
    original,augmented=read_jsonl(original_path),read_jsonl(augmented_path)
    views=matched_views(original,augmented,base['labels'])
    if (views['original']['labeled']['clips'],views['augmented']['labeled']['clips'],views['original']['dev']['clips'])!=(416,442,142):
        raise ValueError('Protocol requires exact416/442 train and142 development clips')
    if benchmark_identity(augmented)!=evidence['augmented_benchmark_identity']:raise ValueError('Augmented task identity changed')
    directory=Path(output_root)/base['selection_sha256'][:16];directory.mkdir(parents=True,exist_ok=True);destination=directory/'plan.json'
    if destination.exists():raise FileExistsError('Augmentation comparison plan exists; do not overwrite')
    private=Path('.artifacts/augmentation')/base['selection_sha256']/'ids.json'
    ids={}
    for name,rows in (('original',original),('augmented',augmented)):
        train,_,dev=populations(rows,base['labels'],1.)
        ids[name]={split:[{key:r[key] for key in ('id','speaker_id','label','split')} for r in values] for split,values in (('labeled',train),('dev',dev))}
    write_json(private,ids)
    result={'schema':'matched-train-augmentation-plan-v1','created_at':utcnow(),'code_commit':revision(),'source_sha256':sha(__file__),
            'protocol_sha256':sha('docs/methods/augmentation-comparison-protocol.md'),'base_plan_file':local_path(base_plan_file),'base_plan_sha256':sha(base_plan_file),
            'augmentation_evidence':local_path(augmentation_evidence),'augmentation_evidence_sha256':sha(augmentation_evidence),
            'augmented_manifest':local_path(augmented_path),'augmented_manifest_sha256':sha(augmented_path),
            'augmented_manifest_digest':digest(augmented),'augmented_benchmark_identity':benchmark_identity(augmented),
            'original_manifest':base['manifest'],'original_benchmark_identity':base['benchmark_identity'],
            'selection_file':base['selection_file'],'selection_sha256':base['selection_sha256'],'labels':base['labels'],'benchmark_track':base['benchmark_track'],
            'recipes':base['recipes'],'views':views,'private_ids_file':str(private),'private_ids_sha256':sha(private),
            'recipe':{'labeled_fraction':1.,'seed':42,'duration':10,'train_limit':10000,'eval_limit':10000,'split':'dev','fit_seconds':300,'bootstrap':0},
            'model_run':False,'test_quality_scored':False,'new_primary_methods':0}
    write_json(destination,result);return result,destination


def validate_plan(path):
    ensure_no_test_runs();value=read_committed_json(path);base=validate_base(value['base_plan_file'])
    if (sha(__file__)!=value['source_sha256'] or sha('docs/methods/augmentation-comparison-protocol.md')!=value['protocol_sha256']
            or sha(value['base_plan_file'])!=value['base_plan_sha256'] or value['recipes']!=base['recipes']
            or sha(value['augmentation_evidence'])!=value['augmentation_evidence_sha256'] or sha(value['private_ids_file'])!=value['private_ids_sha256']):
        raise ValueError('Frozen augmentation plan/source/recipe evidence changed')
    read_committed_json(value['augmentation_evidence'])
    if sha(value['augmented_manifest'])!=value['augmented_manifest_sha256']:raise ValueError('Augmented manifest changed')
    original,augmented=read_jsonl(value['original_manifest']),read_jsonl(value['augmented_manifest'])
    if (Path(value['augmented_manifest']).read_bytes()[:Path(value['original_manifest']).stat().st_size]!=Path(value['original_manifest']).read_bytes()
            or matched_views(original,augmented,value['labels'])!=value['views'] or benchmark_identity(augmented)!=value['augmented_benchmark_identity']):
        raise ValueError('Augmented prefix/population/identity differs')
    return value,base


def augmented_context(value):
    return {'labels':value['labels'],'benchmark_identity':value['augmented_benchmark_identity'],'variants':{'1.0':value['views']['augmented']}}


def base_run(base_plan,recipe,budget):
    state=read_committed_json(Path(base_plan).parent/'development-runs.json')
    if state['plan_sha256']!=sha(base_plan):raise ValueError('Original full-label run checkpoint changed')
    matches=[j for j in state['jobs'] if j['recipe_id']==recipe['recipe_id'] and j['budget']==budget and j['status']=='completed']
    if not matches:raise ValueError('Exact original full-label baseline must complete and be committed first')
    path=matches[-1]['evidence'];return read_committed_json(path),path


def require_complete_baselines(value,base):
    for recipe in value['recipes']:
        for budget in BUDGETS:
            row,_=base_run(value['base_plan_file'],recipe,budget)
            validate_result(base,recipe,budget,row)


def execute_job(plan_file,recipe_id,allow_encoder=False,allocated_model=False,allocation_tag=''):
    value,base=validate_plan(plan_file);recipe=next(r for r in value['recipes'] if r['recipe_id']==recipe_id)
    require_complete_baselines(value,base)
    original,_=base_run(value['base_plan_file'],recipe,1.);validate_result(base,recipe,1.,original)
    from .methods import METHODS
    if METHODS[recipe['method_id']]['feature']!=recipe['feature']:raise ValueError('Frozen feature registry changed')
    from .runner import experiment
    output=Path(plan_file).parent/'experiments'/recipe_id
    with execution_scope(recipe,allow_encoder,allocated_model,allocation_tag):
        row,path=experiment(value['augmented_manifest'],recipe['method_id'],output_root=output,seed=42,train_limit=10000,eval_limit=10000,
                            split='dev',allow_exploratory=value['benchmark_track']=='exploratory',fit_seconds=300,bootstrap=0,duration=10,labeled_fraction=1.,
                            regularization=recipe['estimator_parameters'].get('C'),whisper_model=recipe['feature_model_overrides'].get('whisper'))
    if row['status']=='completed':
        try:
            validate_result(augmented_context(value),recipe,1.,row)
            if row['feature_identities']!=original['feature_identities']:raise ValueError('Matched variants changed frozen feature identity')
        except ValueError as exc:row.update(status='failed',error=str(exc));write_json(path,row)
    return row,path


def run(plan_file,*,allow_encoder=False,allocated_model=False,allocation_tag='',job_seconds=1800,commit=True):
    if allow_encoder and (not allocated_model or not allocation_tag.strip()):raise ValueError('Separate explicit encoder allocation required')
    value,base=validate_plan(plan_file);require_complete_baselines(value,base)
    directory=Path(plan_file).parent;checkpoint=directory/'development-runs.json'
    state=json.loads(checkpoint.read_text()) if checkpoint.exists() else {'schema':'matched-train-augmentation-runs-v1','plan_sha256':sha(plan_file),'jobs':[],'test_quality_scored':False}
    if state['plan_sha256']!=sha(plan_file):raise ValueError('Checkpoint belongs to another plan')
    from .ecapa_study import supervise
    from .campaign import finish_interrupted
    for recipe in value['recipes']:
        baseline,baseline_path=base_run(value['base_plan_file'],recipe,1.);validate_result(base,recipe,1.,baseline)
        complete=[j for j in state['jobs'] if j['recipe_id']==recipe['recipe_id'] and j['status']=='completed']
        if complete:
            validate_result(augmented_context(value),recipe,1.,read_committed_json(complete[-1]['evidence']));continue
        output=directory/'experiments'/recipe['recipe_id']/recipe['method_id'];before=set(output.glob('*.json'))
        logs=Path('.artifacts/augmentation')/value['selection_sha256'];logs.mkdir(parents=True,exist_ok=True);log=logs/f"{recipe['recipe_id']}-{len(state['jobs'])}.log"
        command=[sys.executable,'-m','ptdialect.augmentation_study','job',str(plan_file),'--recipe-id',recipe['recipe_id']]
        if allow_encoder:command+=['--allow-encoder','--allocated-model','--allocation-tag',allocation_tag]
        guard=supervise(command,log,job_seconds);owned=sorted(set(output.glob('*.json'))-before)
        if guard['guard_status']!='completed':finish_interrupted(owned,'timed_out' if guard['guard_status']=='timed_out' else 'failed','Augmentation parent: '+guard['guard_status'])
        row=json.loads(owned[-1].read_text()) if len(owned)==1 else {};status=row.get('status','failed')
        if len(owned)!=1 or guard['guard_status']!='completed':status='timed_out' if guard['guard_status']=='timed_out' else 'failed'
        state['jobs'].append({'recipe_id':recipe['recipe_id'],'status':status,'evidence':str(owned[0]) if len(owned)==1 else None,
                              'original_full_label_baseline':baseline_path,'watchdog':guard,'log':str(log),'allocation_tag':allocation_tag,'cache_miss_encoder_allowed':allow_encoder})
        write_json(checkpoint,state)
        if commit:_commit([*owned,checkpoint],f"research(augmentation): frozen {recipe['method_id']} full-label {status}")
    return state


def choose_with_data_tie(candidates):
    # Original data is the lower annotation burden at otherwise identical keys.
    ordered=sorted(candidates,key=lambda row:row['data_choice']!='original')
    return choose_candidate(ordered)


def freeze(plan_file,*,cost_file='results/infrastructure/feature-costs.json',commit=True):
    value,base=validate_plan(plan_file);directory=Path(plan_file).parent
    base_choice_path=Path(value['base_plan_file']).parent/'deployment-choice.json';base_choice=read_committed_json(base_choice_path)
    if base_choice['plan_sha256']!=value['base_plan_sha256']:raise ValueError('Original label-budget choice belongs to another plan')
    original_freeze_hashes={path:sha(path) for path in [value['selection_file'],str(base_choice_path),*base_choice['both_budget_test_freezes']]}
    for path in original_freeze_hashes:read_committed_json(path)
    state=read_committed_json(directory/'development-runs.json');costs=read_committed_json(cost_file)
    if state['plan_sha256']!=sha(plan_file):raise ValueError('Augmentation run checkpoint differs')
    from .costs import feature_cost
    candidates=[]
    for recipe in value['recipes']:
        identities=None
        for data_choice,budget in (('original',.8),('original',1.),('augmented',1.)):
            if data_choice=='original':row,path=base_run(value['base_plan_file'],recipe,budget);context=base;annotation=base['variants'][str(budget)]['labeled']
            else:
                matches=[j for j in state['jobs'] if j['recipe_id']==recipe['recipe_id'] and j['status']=='completed']
                if not matches:raise ValueError('All three augmented1.0 jobs must complete and be committed before selection')
                path=matches[-1]['evidence'];row=read_committed_json(path);context=augmented_context(value);annotation=value['views']['augmented']['labeled']
            validate_result(context,recipe,budget,row)
            if identities is not None and row['feature_identities']!=identities:raise ValueError('Data/budget variants have different frozen feature identities')
            identities=row['feature_identities'];cost=feature_cost(row['feature'],costs,identities=identities)
            estimate=cost['estimated_rtf']+recipe['source_classifier_rtf'] if cost['known'] and recipe['source_classifier_rtf'] is not None else None
            candidates.append({'recipe_id':recipe['recipe_id'],'data_choice':data_choice,'budget':budget,'shortlist_order':recipe['shortlist_order'],
                               'score':row['metrics']['speaker_balanced_macro_f1'],'estimated_inference_rtf':estimate,'cost':cost,'fixed_source_head_rtf':recipe['source_classifier_rtf'],
                               'evidence':path,'evidence_sha256':sha(path),'benchmark_identity':context['benchmark_identity'],'annotation_cost_proxy':annotation})
    winner=choose_with_data_tie(candidates);chosen=next(r for r in value['recipes'] if r['recipe_id']==winner['recipe_id'])
    final_path=directory/'final-deployment-choice.json';test_path=directory/'final-deployment-test.json'
    if final_path.exists() or test_path.exists():raise FileExistsError('Final deployment freeze exists; do not overwrite')
    manifest=value['augmented_manifest'] if winner['data_choice']=='augmented' else value['original_manifest'];mid=chosen['method_id']
    test={'schema':'augmentation-compatible-test-freeze-v1','created_at':utcnow(),'code_commit':revision(),'benchmark_identity':winner['benchmark_identity'],
          'benchmark_track':value['benchmark_track'],'manifest_digest':digest(read_jsonl(manifest)),'finalists':[mid],'validation_winner':mid,
          'selected_estimator_parameters':{mid:chosen['estimator_parameters']},'selected_feature_model_overrides':{mid:chosen['feature_model_overrides']},
          'selected_feature_override_helper_sha256':{mid:chosen['feature_override_helper_sha256']},'selected_feature_revisions':{mid:chosen['feature_revisions']},
          'selected_feature_routing':{mid:chosen.get('feature_routing')},
          'selection_run_ids':[Path(winner['evidence']).stem],'training_data_choice':winner['data_choice'],'manifest':manifest,
          'test_recipe':{'seeds':[17,42,73],'duration_seconds':[3,10],'labeled_fraction':winner['budget'],'maximum_per_label_train':10000,'maximum_per_label_test':10000,'bootstrap_speaker_resamples':1000},
          'original_selection_sha256':value['selection_sha256'],'augmentation_plan_sha256':sha(plan_file),
          'notes':['Selected from nine matched full-development variants before any detector test.','Original primary and original label-budget freezes remain unchanged.','Original99 test examples are shared across training views, not independent repeated-test evidence.']}
    write_json(test_path,test)
    final={'schema':'nine-variant-deployment-choice-v1','created_at':utcnow(),'code_commit':revision(),'plan_sha256':sha(plan_file),'candidates':candidates,
           'selected':winner,'selected_recipe':chosen,'selected_manifest':manifest,'test_selection':str(test_path),'base_choice_sha256':sha(base_choice_path),
           'original_freeze_hashes':original_freeze_hashes,'cost_file_sha256':sha(cost_file),'test_quality_scored':False,'test_execution_in_this_helper':False,
           'rule':'Original<.005 qualified inference-cost near-tie rule; all unknown highestF1; equal cost higherF1, exact ties shortlist order/smaller budget/original data.'}
    write_json(final_path,final)
    if any(sha(path)!=expected for path,expected in original_freeze_hashes.items()):raise ValueError('An original primary/budget freeze mutated')
    if commit:_commit([test_path,final_path],'research(augmentation): freeze final development data choice before any test')
    return final


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('plan');p.add_argument('base_plan_file');p.add_argument('--augmentation-evidence',default='results/data/cv22-trainplus-v1.json');p.add_argument('--augmented-manifest',default='.artifacts/data/benchmark-regional-cv22-trainplus-v1.jsonl');p.add_argument('--output-root',default='results/augmentation')
    for action in ('run','job'):
        p=sub.add_parser(action);p.add_argument('plan_file');p.add_argument('--allow-encoder',action='store_true');p.add_argument('--allocated-model',action='store_true');p.add_argument('--allocation-tag',default='')
        if action=='job':p.add_argument('--recipe-id',required=True)
        else:p.add_argument('--job-seconds',type=int,default=1800);p.add_argument('--no-commit',action='store_true')
    p=sub.add_parser('freeze');p.add_argument('plan_file');p.add_argument('--cost-file',default='results/infrastructure/feature-costs.json');p.add_argument('--no-commit',action='store_true')
    args=vars(parser.parse_args());action=args.pop('action')
    if 'no_commit' in args:args['commit']=not args.pop('no_commit')
    if action=='plan':result,path=plan(**args);print(json.dumps({'plan':str(path),'views':result['views']},indent=2))
    elif action=='job':row,path=execute_job(**args);print(json.dumps({'status':row['status'],'evidence':str(path)}));sys.exit(0 if row['status']=='completed' else 2)
    else:print(json.dumps(run(**args) if action=='run' else freeze(**args),indent=2))


if __name__=='__main__':main()
