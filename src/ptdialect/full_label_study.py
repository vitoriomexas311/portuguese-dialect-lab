"""Full-dev label-budget extension; immutable shortlist, no test execution."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from .benchmark import balanced_subset, benchmark_identity, summary, validate_isolation
from .io import digest, read_committed_json, read_jsonl, revision, utcnow, write_json
from .runner import labeled_pool_split

BUDGETS = (.8, 1.)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def local_path(path): return str(Path(path).resolve().relative_to(Path.cwd().resolve()))


def ensure_no_test_runs(root='results'):
    for path in Path(root).rglob('*.json'):
        row=json.loads(path.read_text())
        if (isinstance(row,dict) and str(row.get('method_id','')).startswith('D')
                and row.get('evaluation_split')=='test' and not row.get('synthetic',False)):
            raise ValueError('Full-label adaptive selection must precede any detection test run: '+str(path))


def populations(records, labels, budget, train_cap=10000, dev_cap=10000):
    train = balanced_subset([r for r in records if r['split']=='train' and r['label'] in labels], train_cap, seed=42)
    dev = balanced_subset([r for r in records if r['split']=='dev' and r['label'] in labels], dev_cap, seed=42)
    labeled, pool = labeled_pool_split(train, budget, 42)
    return labeled, pool, dev


def support(rows):
    def aggregate(items):
        return {'clips':len(items), 'groups':len({r['speaker_id'] for r in items}),
                'original_audio_seconds':sum(float(r['duration']) for r in items),
                'condition_audio_seconds':sum(min(10,float(r['duration'])) for r in items),
                'ordered_id_digest':digest([r['id'] for r in items]),
                'ordered_group_digest':digest([r['speaker_id'] for r in items])}
    return {**aggregate(rows),'per_label':{label:aggregate([r for r in rows if r['label']==label]) for label in sorted({r['label'] for r in rows})}}


def difference(new, old):
    new_ids, old_ids = {r['id'] for r in new}, {r['id'] for r in old}
    return {'same_ordered_ids':[r['id'] for r in new]==[r['id'] for r in old],
            'added_clips':len(new_ids-old_ids),'removed_clips':len(old_ids-new_ids)}


def recipe_from_source(selection, method, run_id, source, index):
    parameters=selection.get('selected_estimator_parameters',{}).get(method,{})
    overrides=selection.get('selected_feature_model_overrides',{}).get(method,{})
    pins=selection.get('selected_feature_revisions',{}).get(method,{})
    helper=selection.get('selected_feature_override_helper_sha256',{}).get(method)
    routing=selection.get('selected_feature_routing',{}).get(method)
    if method=='D35': raise ValueError('D35 needs its explicit allocated adapter protocol; no head surrogate')
    if set(parameters)-{'C'} or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0 for v in parameters.values()):
        raise ValueError('Only exact frozen positive C parameter is supported')
    from .model_variants import normalize_overrides
    normalize_overrides(overrides)
    if overrides and (method!='D11' or not helper): raise ValueError('Frozen checkpoint override requires D11 helper identity')
    if any(not isinstance(pin,str) or len(pin)!=40 or any(c not in '0123456789abcdef' for c in pin) for pin in pins.values()):
        raise ValueError('Frozen model revisions must be immutable40-character SHAs')
    expected_pins={i['model_id']:i['revision'] for i in source.get('feature_identities',[]) if 'model_id' in i}
    portable=source.get('benchmark_identity')
    legacy_digest=selection.get('manifest_digest')
    legacy_bound=(portable is None and isinstance(legacy_digest,str) and len(legacy_digest)==64
                  and source.get('manifest_digest')==legacy_digest)
    identity_bound=portable==selection['benchmark_identity'] or legacy_bound
    if (source['run_id']!=run_id or source['method_id']!=method or source.get('status')!='completed'
            or source.get('evaluation_split')!='dev' or source.get('seed')!=42 or source.get('condition_seconds')!=10
            or source.get('labeled_fraction')!=.8 or not identity_bound
            or source.get('estimator_parameters',{})!=parameters or source.get('feature_model_overrides',{})!=overrides
            or expected_pins!=pins or source.get('feature_override_helper_sha256')!=helper
            or (method=='D38' and (not routing or source.get('feature_routing')!=routing))):
        raise ValueError('Selected source run differs from frozen recipe')
    key={'method_id':method,'estimator_parameters':parameters,'feature_model_overrides':overrides,'feature_revisions':pins}
    return {'recipe_id':f'{index}-{method}-{digest(key)[:10]}',**key,'feature':source['feature'],
            'feature_override_helper_sha256':helper,'feature_routing':routing,'source_run_id':run_id,
            'source_identity_binding':('exact_original_manifest_digest_legacy_missing_portable_identity' if legacy_bound
                                       else 'portable_benchmark_identity'),
            'source_feature_identities':source.get('feature_identities',[]),
            'source_classifier_rtf':(source['predict_seconds']/source['evaluation_audio_seconds'] if
                                     all(isinstance(source.get(k),(int,float)) and math.isfinite(source[k]) and source[k]>0
                                         for k in ('predict_seconds','evaluation_audio_seconds')) else None),
            'shortlist_order':index}


def plan(manifest, selection_file, *, screening_complete=False, output_root='results/full-label'):
    if not screening_complete: raise ValueError('All planned .8 screening, including medium/D38, must be completed and attested first')
    ensure_no_test_runs()
    selection=read_committed_json(selection_file); selection_sha=sha(selection_file)
    methods=selection.get('finalists',[]); runs=selection.get('selection_run_ids',[])
    if len(methods)!=3 or len(set(methods))!=3 or len(runs)!=3 or selection.get('test_recipe',{}).get('labeled_fraction')!=.8:
        raise ValueError('Committed original three-method .8 finalist selection required')
    records=read_jsonl(manifest);validate_isolation(records)
    if benchmark_identity(records)!=selection['benchmark_identity'] or digest(records)!=selection['manifest_digest']:
        raise ValueError('Exact original selection manifest required')
    info=summary(records)
    exploratory=selection.get('benchmark_track')=='exploratory'
    if exploratory:
        labels=sorted(label for label,value in info.items() if value['splits']['train']['speakers']>=2 and value['splits']['dev']['speakers']>=2)
    else:
        labels=sorted(label for label,value in info.items() if value['primary_eligible'])
    if len(labels)<2:raise ValueError('At least two original eligible labels required')
    for label in labels:
        for split in ('train','dev'):
            if sum(r['label']==label and r['split']==split for r in records)>10000:
                raise ValueError('Full split exceeds10000-per-label cap; new protocol required')
    screen_train,screen_pool,screen_dev=populations(records,labels,.8,150,50)
    recipes=[]
    for index,(method,run_id) in enumerate(zip(methods,runs)):
        path=Path('results/experiments')/method/f'{run_id}.json';source=read_committed_json(path)
        if source['training_digest']!=digest([r['id'] for r in screen_train]) or source['evaluation_digest']!=digest([r['id'] for r in screen_dev]) or source['labels']!=labels:
            raise ValueError('Selected source is not the exact original matched screening population')
        recipe=recipe_from_source(selection,method,run_id,source,index)
        recipe.update(source_path=local_path(path),source_sha256=sha(path));recipes.append(recipe)
    directory=Path(output_root)/selection_sha[:16];directory.mkdir(parents=True,exist_ok=True)
    destination=directory/'plan.json'
    if destination.exists():raise FileExistsError('Versioned full-label plan already exists; do not overwrite')
    private=Path('.artifacts/full-label')/selection_sha/'ids.json'
    indices={'screening_labeled':screen_train,'screening_pool':screen_pool,'screening_dev':screen_dev}
    variants={}
    dev_digest=None
    for budget in BUDGETS:
        labeled,pool,dev=populations(records,labels,budget)
        current=digest([r['id'] for r in dev])
        if dev_digest is not None and current!=dev_digest:raise ValueError('Full-development IDs differ across budgets')
        dev_digest=current
        key=str(budget);indices[key+'/labeled']=labeled;indices[key+'/pool']=pool;indices[key+'/dev']=dev
        variants[key]={'labeled':support(labeled),'pool':support(pool),'dev':support(dev),
                       'labeled_vs_screening':difference(labeled,screen_train),'dev_vs_screening':difference(dev,screen_dev)}
    write_json(private,{name:[{key:r[key] for key in ('id','speaker_id','label','split')} for r in rows] for name,rows in indices.items()})
    result={'schema':'full-label-plan-v1','created_at':utcnow(),'code_commit':revision(),'source_sha256':sha(__file__),
            'protocol_sha256':sha('docs/methods/full-label-protocol.md'),'screening_complete_attested':True,
            'selection_file':local_path(selection_file),'selection_sha256':selection_sha,
            'manifest':local_path(manifest),'manifest_digest':digest(records),'benchmark_identity':selection['benchmark_identity'],
            'benchmark_track':selection['benchmark_track'],'labels':labels,'recipes':recipes,
            'recipe':{'seed':42,'duration':10,'train_limit':10000,'eval_limit':10000,'labeled_fractions':BUDGETS,'split':'dev','bootstrap':0,'fit_seconds':300},
            'screening':{'labeled':support(screen_train),'dev':support(screen_dev)},'variants':variants,
            'private_ids_file':str(private),'private_ids_sha256':sha(private),'test_audio_accessed':False,
            'cost_note':'Existing labels; clip/group/audio totals are annotation proxies, not measured human time or expenditure.'}
    write_json(destination,result);return result,destination


def validate_plan(path):
    ensure_no_test_runs()
    value=read_committed_json(path)
    if sha(__file__)!=value['source_sha256'] or sha('docs/methods/full-label-protocol.md')!=value['protocol_sha256']:
        raise ValueError('Full-label helper/protocol changed; create a new versioned plan')
    selection=read_committed_json(value['selection_file'])
    if sha(value['selection_file'])!=value['selection_sha256']:raise ValueError('Original primary freeze changed')
    records=read_jsonl(value['manifest']);validate_isolation(records)
    if digest(records)!=value['manifest_digest'] or benchmark_identity(records)!=value['benchmark_identity']:
        raise ValueError('Planned manifest changed')
    if sha(value['private_ids_file'])!=value['private_ids_sha256']:raise ValueError('Private full-label ID index changed')
    for recipe in value['recipes']:
        source=read_committed_json(recipe['source_path'])
        if sha(recipe['source_path'])!=recipe['source_sha256']:raise ValueError('Original selected source changed')
        expected=recipe_from_source(selection,recipe['method_id'],recipe['source_run_id'],source,recipe['shortlist_order'])
        if any(recipe[key]!=expected[key] for key in expected):raise ValueError('Planned recipe differs from original selection')
    expected_dev=None
    for budget in BUDGETS:
        labeled,pool,dev=populations(records,value['labels'],budget)
        expected=value['variants'][str(budget)]
        if any(expected[key]!=support(rows) for key,rows in (('labeled',labeled),('pool',pool),('dev',dev))):
            raise ValueError('Committed full-label cost/population plan is inconsistent with the manifest')
        current=digest([r['id'] for r in dev])
        if expected_dev is not None and current!=expected_dev:raise ValueError('Full-development IDs differ across budgets')
        expected_dev=current
    return value


@contextmanager
def execution_scope(recipe, allow_encoder, allocated_model, allocation_tag):
    if allow_encoder and (not allocated_model or not allocation_tag.strip()):
        raise ValueError('Cache-miss encoders require separate explicit model allocation/tag')
    from . import features
    from .model_variants import helper_sha256
    if recipe['feature_override_helper_sha256'] and recipe['feature_override_helper_sha256']!=helper_sha256():
        raise ValueError('Frozen model-override helper changed')
    if recipe.get('method_id')=='D38':
        from .extended_features import routing_provenance
        if routing_provenance(recipe['feature'])!=recipe.get('feature_routing'):
            raise ValueError('Frozen four-encoder routing/estimator source changed')
    old=dict(features.MODEL_REVISIONS)
    try:
        features.MODEL_REVISIONS.clear();features.MODEL_REVISIONS.update(recipe['feature_revisions'])
        with ExitStack() as stack:
            if not allow_encoder:
                def deny(*a,**k):raise RuntimeError('Full-label cache-only guard: encoder/audio/worker launch forbidden')
                stack.enter_context(patch.object(features,'_FrozenEncoder',side_effect=deny))
                stack.enter_context(patch.object(features,'_audio',side_effect=deny))
                from . import mlx_features
                stack.enter_context(patch.object(mlx_features,'_execute',side_effect=deny))
            yield
    finally:
        features.MODEL_REVISIONS.clear();features.MODEL_REVISIONS.update(old)


def validate_result(value,recipe,budget,row):
    expected=value['variants'][str(budget)]
    pins={i['model_id']:i['revision'] for i in row.get('feature_identities',[]) if 'model_id' in i}
    if (row.get('status')!='completed' or row.get('evaluation_split')!='dev' or row.get('method_id')!=recipe['method_id']
            or row.get('seed')!=42 or row.get('condition_seconds')!=10 or row.get('labeled_fraction')!=budget
            or row.get('training_digest')!=expected['labeled']['ordered_id_digest']
            or row.get('evaluation_digest')!=expected['dev']['ordered_id_digest']
            or row.get('labels')!=value['labels'] or row.get('estimator_parameters',{})!=recipe['estimator_parameters']
            or row.get('feature_model_overrides',{})!=recipe['feature_model_overrides'] or pins!=recipe['feature_revisions']
            or row.get('benchmark_identity')!=value['benchmark_identity']
            or (recipe['method_id']=='D38' and row.get('feature_routing')!=recipe.get('feature_routing'))):
        raise ValueError('Full-label result differs from frozen recipe/population/pins')
    return True


def execute_job(plan_file, recipe_id, budget, allow_encoder=False, allocated_model=False, allocation_tag=''):
    value=validate_plan(plan_file)
    recipe=next(row for row in value['recipes'] if row['recipe_id']==recipe_id)
    if budget not in BUDGETS:raise ValueError('Only frozen .8/1.0 budgets supported')
    from .methods import METHODS
    if METHODS[recipe['method_id']]['feature']!=recipe['feature']:raise ValueError('Frozen method feature registry changed')
    output=Path(plan_file).parent/'experiments'/recipe_id/str(budget)
    from .runner import experiment
    with execution_scope(recipe,allow_encoder,allocated_model,allocation_tag):
        row,path=experiment(value['manifest'],recipe['method_id'],output_root=output,seed=42,train_limit=10000,
                            eval_limit=10000,split='dev',allow_exploratory=value['benchmark_track']=='exploratory',
                            fit_seconds=300,bootstrap=0,duration=10,labeled_fraction=budget,
                            regularization=recipe['estimator_parameters'].get('C'),whisper_model=recipe['feature_model_overrides'].get('whisper'))
    if row['status']=='completed':
        try: validate_result(value,recipe,budget,row)
        except ValueError as exc:
            row.update(status='failed',error=str(exc));write_json(path,row)
    return row,path


def _commit(paths,message):
    subprocess.run(['git','add',*[str(path) for path in paths]],check=True)
    subprocess.run(['git','commit','-m',message],check=True)


def run(plan_file, *, allow_encoder=False, allocated_model=False, allocation_tag='', job_seconds=1800, commit=True):
    if allow_encoder and (not allocated_model or not allocation_tag.strip()):raise ValueError('Explicit model allocation required before cache-miss execution')
    value=validate_plan(plan_file);directory=Path(plan_file).parent;checkpoint=directory/'development-runs.json'
    state=json.loads(checkpoint.read_text()) if checkpoint.exists() else {'schema':'full-label-runs-v1','plan_sha256':sha(plan_file),'jobs':[],'test_audio_accessed':False}
    if state['plan_sha256']!=sha(plan_file):raise ValueError('Existing checkpoint belongs to a different committed plan')
    from .ecapa_study import supervise
    from .campaign import finish_interrupted
    for recipe in value['recipes']:
        for budget in BUDGETS:
            key=f"{recipe['recipe_id']}/{budget}"
            prior=[j for j in state['jobs'] if j['job_key']==key and j['status']=='completed']
            if prior:
                validate_result(value,recipe,budget,read_committed_json(prior[-1]['evidence']));continue
            output=directory/'experiments'/recipe['recipe_id']/str(budget)/recipe['method_id']
            before=set(output.glob('*.json'))
            logs=Path('.artifacts/full-label')/value['selection_sha256'];logs.mkdir(parents=True,exist_ok=True)
            log=logs/f"{recipe['recipe_id']}-{budget}-{len(state['jobs'])}.log"
            command=[sys.executable,'-m','ptdialect.full_label_study','job',str(plan_file),'--recipe-id',recipe['recipe_id'],'--budget',str(budget)]
            if allow_encoder:command+=['--allow-encoder','--allocated-model','--allocation-tag',allocation_tag]
            guard=supervise(command,log,job_seconds)
            owned=sorted(set(output.glob('*.json'))-before)
            if guard['guard_status']!='completed':finish_interrupted(owned,'timed_out' if guard['guard_status']=='timed_out' else 'failed',f"Full-label parent guard: {guard['guard_status']}")
            row=json.loads(owned[-1].read_text()) if len(owned)==1 else {}
            status=row.get('status','failed')
            if len(owned)!=1 or guard['guard_status']!='completed':status='failed' if guard['guard_status']!='timed_out' else 'timed_out'
            job={'job_key':key,'recipe_id':recipe['recipe_id'],'budget':budget,'status':status,'watchdog':guard,
                 'evidence':str(owned[0]) if len(owned)==1 else None,'log':str(log),'cache_miss_encoder_allowed':allow_encoder,'allocation_tag':allocation_tag}
            state['jobs'].append(job);write_json(checkpoint,state)
            if commit:_commit([*owned,checkpoint],f"research(full-label): {recipe['method_id']} budget{budget} {status}")
    return state


def choose_candidate(candidates):
    """Original <.005 cost near-tie rule; stable recipe/budget exact ties."""
    if not candidates:raise ValueError('No matched completed development candidates')
    best=max(row['score'] for row in candidates)
    near=[row for row in candidates if best-row['score']<.005]
    known=[row for row in near if row['estimated_inference_rtf'] is not None]
    if known:
        return min(known,key=lambda row:(row['estimated_inference_rtf'],-row['score'],row['shortlist_order'],row['budget']))
    return min(near,key=lambda row:(-row['score'],row['shortlist_order'],row['budget']))


def freeze(plan_file, *, cost_file='results/infrastructure/feature-costs.json', commit=True):
    value=validate_plan(plan_file);directory=Path(plan_file).parent;checkpoint=directory/'development-runs.json'
    state=read_committed_json(checkpoint);costs=read_committed_json(cost_file)
    if state['plan_sha256']!=sha(plan_file):raise ValueError('Full-development run checkpoint mismatch')
    from .costs import feature_cost
    candidates=[]
    for recipe in value['recipes']:
        for budget in BUDGETS:
            matches=[j for j in state['jobs'] if j['recipe_id']==recipe['recipe_id'] and j['budget']==budget and j['status']=='completed']
            if not matches:raise ValueError('All six frozen full-development jobs must complete before deployment freeze')
            path=matches[-1]['evidence'];row=read_committed_json(path)
            validate_result(value,recipe,budget,row)
            cost=feature_cost(row['feature'],costs,identities=row['feature_identities'])
            estimate=cost['estimated_rtf']+recipe['source_classifier_rtf'] if cost['known'] and recipe['source_classifier_rtf'] is not None else None
            candidates.append({'recipe_id':recipe['recipe_id'],'budget':budget,'score':row['metrics']['speaker_balanced_macro_f1'],
                               'shortlist_order':recipe['shortlist_order'],'estimated_inference_rtf':estimate,'cost':cost,
                               'fixed_source_head_rtf':recipe['source_classifier_rtf'],'actual_predict_seconds':row['predict_seconds'],
                               'evidence':path,'evidence_sha256':sha(path),'annotation_cost_proxy':value['variants'][str(budget)]['labeled']})
    # Stabilize same-recipe budget costs by exact full feature identity; no budget
    # variant may gain a speed tie merely because its feature identity drifted.
    for recipe in value['recipes']:
        pair=[r for r in candidates if r['recipe_id']==recipe['recipe_id']]
        if pair[0]['estimated_inference_rtf']!=pair[1]['estimated_inference_rtf']:
            raise ValueError('Same frozen recipe budget variants have different qualified inference costs')
    winner=choose_candidate(candidates);chosen=next(r for r in value['recipes'] if r['recipe_id']==winner['recipe_id'])
    original=read_committed_json(value['selection_file']);paths=[]
    choice_path=directory/'deployment-choice.json'
    budget_paths=[directory/f'deployment-test-budget-{budget}.json' for budget in BUDGETS]
    if any(p.exists() for p in [choice_path,*budget_paths]):raise FileExistsError('Deployment/budget freezes already exist; do not overwrite')
    for budget,path in zip(BUDGETS,budget_paths):
        mid=chosen['method_id'];record={key:original[key] for key in ('benchmark_identity','benchmark_track','manifest_digest')}
        record.update(schema='full-label-compatible-test-freeze-v1',created_at=utcnow(),code_commit=revision(),finalists=[mid],validation_winner=mid,
                      selected_estimator_parameters={mid:chosen['estimator_parameters']},selected_feature_model_overrides={mid:chosen['feature_model_overrides']},
                      selected_feature_override_helper_sha256={mid:chosen['feature_override_helper_sha256']},selected_feature_revisions={mid:chosen['feature_revisions']},
                      selected_feature_routing={mid:chosen.get('feature_routing')},
                      selection_run_ids=[Path(next(r['evidence'] for r in candidates if r['recipe_id']==chosen['recipe_id'] and r['budget']==budget)).stem],
                      test_recipe={'seeds':[17,42,73],'duration_seconds':[3,10],'labeled_fraction':budget,'maximum_per_label_train':10000,'maximum_per_label_test':10000,'bootstrap_speaker_resamples':1000},
                      original_selection_sha256=value['selection_sha256'],full_development_plan_sha256=sha(plan_file),
                      notes=['Separate deployment label-budget comparison; original primary .8 selection remains unchanged.','Chosen only on matched full-development scores; no test quality used.'])
        write_json(path,record);paths.append(path)
    choice={'schema':'full-label-deployment-choice-v1','created_at':utcnow(),'code_commit':revision(),'plan_sha256':sha(plan_file),
            'original_selection_file':value['selection_file'],'original_selection_sha256':value['selection_sha256'],
            'candidates':candidates,'selected':winner,'selected_recipe':chosen,'cost_file_sha256':sha(cost_file),
            'rule':'Original <.005 macro-F1 near-tie rule; qualified inference cost wins, unknown cannot win speed tie; all unknown highest F1. Same-cost highest F1, exact tie original shortlist order then smaller budget.',
            'both_budget_test_freezes':[str(p) for p in budget_paths],'test_audio_accessed':False,'test_execution_in_this_helper':False}
    write_json(choice_path,choice);paths.append(choice_path)
    if sha(value['selection_file'])!=value['selection_sha256']:raise ValueError('Original primary selection mutated')
    if commit:_commit(paths,'research(full-label): freeze deployment choice and both test label budgets before test')
    return choice


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('plan');p.add_argument('manifest');p.add_argument('selection_file');p.add_argument('--screening-complete',action='store_true');p.add_argument('--output-root',default='results/full-label')
    for action in ('run','job'):
        p=sub.add_parser(action);p.add_argument('plan_file');p.add_argument('--allow-encoder',action='store_true');p.add_argument('--allocated-model',action='store_true');p.add_argument('--allocation-tag',default='')
        if action=='job':p.add_argument('--recipe-id',required=True);p.add_argument('--budget',type=float,choices=BUDGETS,required=True)
        else:p.add_argument('--job-seconds',type=int,default=1800);p.add_argument('--no-commit',action='store_true')
    p=sub.add_parser('freeze');p.add_argument('plan_file');p.add_argument('--cost-file',default='results/infrastructure/feature-costs.json');p.add_argument('--no-commit',action='store_true')
    args=vars(parser.parse_args());action=args.pop('action')
    if 'no_commit' in args:args['commit']=not args.pop('no_commit')
    if action=='plan':result,path=plan(**args);print(json.dumps({'plan':str(path),'variants':result['variants']},indent=2))
    elif action=='job':row,path=execute_job(**args);print(json.dumps({'status':row['status'],'evidence':str(path)}));sys.exit(0 if row['status']=='completed' else 2)
    else:print(json.dumps(run(**args) if action=='run' else freeze(**args),indent=2))


if __name__=='__main__':main()
