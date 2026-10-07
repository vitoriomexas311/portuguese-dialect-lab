"""After-freeze VoxForge challenge for one exact tested national artifact."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from .benchmark import benchmark_identity,validate_isolation
from .io import digest,read_committed_json,read_jsonl,revision,utcnow,write_json
from .full_label_study import _commit,execution_scope,populations,sha

CHALLENGE_SHA='0ee7b60d8f34f4cbea7d1f30e71607056cdfdeca4daf565b5e93270375d5f692'
LABELS=['pt-BR','pt-PT']
UNSUPPORTED={'text_char','text_word','acoustic_text','phone_ngram','whisper_audio_lora'}
SOURCE_FILES=('external_challenge.py','inference.py','metrics.py','features.py','feature_dispatch.py','extended_features.py',
              'model_variants.py','estimators.py','balanced_estimators.py','four_encoder.py','full_label_study.py')


def source_bindings():
    root=Path(__file__).parent
    return {name:sha(root/name) for name in SOURCE_FILES}


def binding(choice,selection,test,selection_path,artifact_sha):
    recipe=choice['selected_recipe'];selected=choice['selected'];method=recipe['method_id'];budget=selected['budget']
    allowed=choice.get('both_budget_test_freezes') or [choice.get('test_selection')]
    if Path(selection_path).resolve() not in {Path(path).resolve() for path in allowed if path}:raise ValueError('Test selection is outside committed deployment choice')
    pins={i['model_id']:i['revision'] for i in test.get('feature_identities',[]) if 'model_id' in i}
    if (selection.get('finalists')!=[method] or selection.get('test_recipe',{}).get('labeled_fraction')!=budget
            or test.get('status')!='completed' or test.get('evaluation_split')!='test' or test.get('seed')!=42
            or test.get('condition_seconds')!=10 or test.get('labels')!=LABELS or test.get('method_id')!=method
            or test.get('selection_freeze')!=selection or test.get('labeled_fraction')!=budget
            or test.get('benchmark_identity')!=selection.get('benchmark_identity')
            or test.get('estimator_parameters',{})!=recipe['estimator_parameters']
            or test.get('feature_model_overrides',{})!=recipe['feature_model_overrides'] or pins!=recipe['feature_revisions']
            or selection.get('selected_estimator_parameters',{}).get(method,{})!=recipe['estimator_parameters']
            or selection.get('selected_feature_model_overrides',{}).get(method,{})!=recipe['feature_model_overrides']
            or selection.get('selected_feature_revisions',{}).get(method,{})!=recipe['feature_revisions']
            or selection.get('selected_feature_override_helper_sha256',{}).get(method)!=recipe.get('feature_override_helper_sha256')
            or (recipe.get('feature_override_helper_sha256') and test.get('feature_override_helper_sha256')!=recipe['feature_override_helper_sha256'])
            or (method=='D38' and (test.get('feature_routing')!=recipe.get('feature_routing')
                                   or selection.get('selected_feature_routing',{}).get(method)!=recipe.get('feature_routing')))):
        raise ValueError('Requires the exact chosen national seed42/10s completed canonical test recipe')
    if not test.get('model_artifact_sha256') or artifact_sha!=test['model_artifact_sha256']:
        raise ValueError('Canonical tested-artifact SHA256 is missing or mismatched')
    if test.get('feature') in UNSUPPORTED:raise ValueError('Lexical/hypothesis/manual LoRA challenge needs a separate frozen protocol')
    if not isinstance(test.get('temperature'),dict) or not isinstance(test.get('abstention_threshold'),dict):
        raise ValueError('Canonical stored calibration/threshold are required; no fallback')
    return recipe


def header_cohort(rows,forbidden,header_reader,*,expected_counts=True):
    """All rows or fail: cryptographic/header I/O only, never waveform read."""
    if expected_counts:
        counts={label:(sum(r['label']==label for r in rows),len({r['speaker_id'] for r in rows if r['label']==label})) for label in LABELS}
        if len(rows)!=830 or counts!={'pt-BR':(814,90),'pt-PT':(16,2)}:raise ValueError('Whole frozen830/92 reserved cohort required')
    validate_isolation(rows)
    forbidden_keys={(field,str(r[field])) for r in forbidden for field in ('speaker_id','recording_id') if r.get(field)}
    forbidden_hashes=set()
    for row in forbidden:
        actual=sha(row['path'])
        if row.get('audio_sha256') and actual!=row['audio_sha256']:raise ValueError('Canonical source audio changed')
        forbidden_hashes.add(actual)
    labels_by_account=defaultdict(set);hash_accounts=defaultdict(set);private=[];rates=Counter();channels=Counter()
    for row in rows:
        if (row.get('dataset')!='voxforge-pt' or row.get('split')!='test' or row.get('cohort_role')!='external_challenge_only'
                or row.get('label') not in LABELS or not str(row.get('license','')).startswith('GPL-')
                or not row.get('label_provenance')):raise ValueError('Reserved original VoxForge label/rights/role required')
        if any((field,str(row[field])) in forbidden_keys for field in ('speaker_id','recording_id')):
            raise ValueError('Challenge overlaps a canonical source speaker/session key')
        actual=sha(row['path'])
        if actual!=row.get('audio_sha256') or actual in forbidden_hashes:raise ValueError('Challenge audio hash changed/overlaps canonical source')
        h=header_reader(row['path']);duration=float(h.duration)
        if (not math.isfinite(duration) or duration<=0 or h.frames<=0 or h.samplerate<=0 or h.channels<=0
                or abs(duration-float(row['duration']))>max(.1,.02*float(row['duration']))):
            raise ValueError('Whole-cohort header audit failed; no clip filtering allowed')
        labels_by_account[row['speaker_id']].add(row['label']);hash_accounts[actual].add(row['speaker_id'])
        rates[int(h.samplerate)]+=1;channels[int(h.channels)]+=1
        private.append({key:row[key] for key in ('id','path','dataset','source','speaker_id','recording_id','label','label_provenance','license')}
                       | {'duration':duration,'audio_sha256':actual,'frames':int(h.frames),'sample_rate':int(h.samplerate),'channels':int(h.channels)})
    if (len(hash_accounts)!=len(rows) or any(len(v)!=1 for v in labels_by_account.values())
            or any(len(v)!=1 for v in hash_accounts.values())):
        raise ValueError('Mixed account labels or cross-account identical audio require source review')
    return private,{'clips':len(rows),'accounts':len(labels_by_account),'unique_audio_hashes':len(hash_accounts),
                    'by_label':{label:{'clips':sum(r['label']==label for r in private),'accounts':len({r['speaker_id'] for r in private if r['label']==label})} for label in LABELS},
                    'original_header_audio_seconds':sum(r['duration'] for r in private),
                    'first10s_audio_seconds':sum(min(10,r['duration']) for r in private),
                    'header_sample_rate_counts':dict(rates),'header_channel_counts':dict(channels),'waveform_decoded':False}


def qualify_load_cost(cost,table):
    indexed={}
    nodes=list(table.get('features',{}).values())
    nodes.extend(node for variants in table.get('feature_variants',{}).values() for node in variants.values())
    for node in nodes:
        if node.get('event_digest'):indexed[node['event_digest']]=node
    loads=[]
    for item in cost.get('provenance',[]):
        node=indexed.get(item.get('event_digest'),{})
        value=node.get('observed_model_load_seconds_excluded',node.get('event',{}).get('model_load_seconds'))
        if not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
            return {**cost,'load_cost_qualified':False,'observed_component_load_seconds':None}
        loads.append(value)
    return {**cost,'load_cost_qualified':bool(loads),'observed_component_load_seconds':sum(loads) if loads else None}


def forecast(cost,audio_seconds,clips):
    if not cost.get('known') or not cost.get('load_cost_qualified'):
        return {'known':False,'passed':False,'reason':'No qualified exact-identity frontend/load cost; do not subset challenge'}
    loads=cost['observed_component_load_seconds']
    estimated=2*cost['estimated_rtf']*audio_seconds+2*loads+.05*clips+60
    return {'known':True,'passed':estimated<=3300,'estimated_seconds':estimated,'planning_limit_seconds':3300,
            'outer_deadline_seconds':3600,'uncached_frontend_rtf':cost['estimated_rtf'],'observed_component_load_seconds':loads,
            'formula':'2*frontend_RTF*audio_seconds+2*component_load_seconds+0.05*clips+60',
            'scope':'Whole830, fixed allowances; not guaranteed latency; no label-driven filtering'}


def freeze(deployment_choice,test_selection,canonical_test,training_manifest,*,challenge='.artifacts/data/challenge-domain-voxforge.jsonl',
           cost_file='results/infrastructure/feature-costs.json',output_root='results/external-voxforge'):
    choice=read_committed_json(deployment_choice);selection=read_committed_json(test_selection);test=read_committed_json(canonical_test)
    artifact=Path(test['model_artifact']);recipe=binding(choice,selection,test,str(Path(test_selection)),sha(artifact))
    source=read_jsonl(training_manifest);validate_isolation(source)
    if benchmark_identity(source)!=selection['benchmark_identity'] or digest(source)!=selection['manifest_digest']:
        raise ValueError('Canonical source manifest differs from selection')
    labeled,_,_=populations(source,LABELS,choice['selected']['budget'])
    if digest([r['id'] for r in labeled])!=test['training_digest']:raise ValueError('Reconstructed canonical training digest differs')
    if sha(challenge)!=CHALLENGE_SHA:raise ValueError('Original reserved challenge manifest changed')
    rows=read_jsonl(challenge)
    import soundfile as sf
    private,header=header_cohort(rows,source,sf.info)
    from .costs import feature_cost
    costs=read_committed_json(cost_file);cost=qualify_load_cost(feature_cost(test['feature'],costs,identities=test['feature_identities']),costs)
    budget=forecast(cost,header['first10s_audio_seconds'],len(rows))
    directory=Path(output_root)/test['model_artifact_sha256'][:16];directory.mkdir(parents=True,exist_ok=True);path=directory/'freeze.json'
    if path.exists():raise FileExistsError('External challenge freeze exists; do not overwrite')
    private_path=Path('.artifacts/external-voxforge')/test['model_artifact_sha256']/'frozen.json';write_json(private_path,private)
    result={'schema':'chosen-national-voxforge-freeze-v1','created_at':utcnow(),'code_commit':revision(),
            'source_bindings':source_bindings(),'protocol_sha256':sha('docs/methods/voxforge-external-protocol.md'),
            'deployment_choice':str(deployment_choice),'deployment_choice_sha256':sha(deployment_choice),
            'test_selection':str(test_selection),'test_selection_sha256':sha(test_selection),'canonical_test':str(canonical_test),'canonical_test_sha256':sha(canonical_test),
            'training_manifest':str(training_manifest),'training_manifest_sha256':sha(training_manifest),'artifact':str(artifact),
            'artifact_sha256':test['model_artifact_sha256'],'artifact_expected':{key:test.get(key) for key in ('training_digest','labels','feature','feature_identities','feature_routing','code_commit','temperature','abstention_threshold','estimator_parameters','feature_model_overrides','feature_override_helper_sha256')},
            'recipe':recipe,'challenge_manifest':str(challenge),'challenge_manifest_sha256':CHALLENGE_SHA,
            'challenge_identity':benchmark_identity(rows),'ordered_challenge_id_digest':digest([r['id'] for r in rows]),
            'header_audit':header,'private_cohort':str(private_path),'private_cohort_sha256':sha(private_path),
            'cost_file_sha256':sha(cost_file),'cost':cost,'forecast':budget,'quality_scored':False,'model_loaded':False,
            'classification_scope':'Exploratory external broad-variety challenge; only2pt-PTaccounts; no regional/30-target claim',
            'policy':'Fixed first10s benchmark window; original whole830; stored calibration/threshold; no fitting or reselection'}
    write_json(path,result);return result,path


def validate_freeze(path):
    value=read_committed_json(path)
    if source_bindings()!=value['source_bindings'] or sha('docs/methods/voxforge-external-protocol.md')!=value['protocol_sha256']:
        raise ValueError('Frozen challenge evaluation source changed')
    for name in ('deployment_choice','test_selection','canonical_test'):
        read_committed_json(value[name])
        if sha(value[name])!=value[name+'_sha256']:raise ValueError('Frozen deployment/test evidence changed')
    for name,key in (('artifact','artifact_sha256'),('training_manifest','training_manifest_sha256'),('challenge_manifest','challenge_manifest_sha256'),('private_cohort','private_cohort_sha256')):
        if sha(value[name])!=value[key]:raise ValueError('Frozen artifact/cohort input changed')
    choice=read_committed_json(value['deployment_choice']);selection=read_committed_json(value['test_selection']);test=read_committed_json(value['canonical_test'])
    if binding(choice,selection,test,value['test_selection'],sha(value['artifact']))!=value['recipe']:raise ValueError('Chosen artifact recipe changed')
    rows=json.loads(Path(value['private_cohort']).read_text())
    for row in rows:
        if sha(row['path'])!=row['audio_sha256']:raise ValueError('Challenge bytes changed after header freeze')
    if len(rows)!=830 or digest([r['id'] for r in rows])!=value['ordered_challenge_id_digest']:raise ValueError('Whole reserved cohort/order changed')
    return value,rows


def validate_artifact(artifact,expected):
    for key in ('training_digest','labels','feature','code_commit','temperature','abstention_threshold','estimator_parameters','feature_model_overrides','feature_override_helper_sha256'):
        if artifact.get(key)!=expected.get(key):raise ValueError('Tested detector metadata mismatch: '+key)
    if artifact.get('feature_identities')!=expected['feature_identities'] or artifact.get('feature_routing')!=expected.get('feature_routing'):
        raise ValueError('Tested detector component/source routing mismatch')
    calibration=artifact.get('temperature')
    if not isinstance(calibration,dict) or not isinstance(calibration.get('T'),(int,float)) or not math.isfinite(calibration['T']) or calibration['T']<=0:
        raise ValueError('Valid stored temperature required before feature extraction')
    if not isinstance(artifact.get('feature_width'),int) or artifact['feature_width']<=0:raise ValueError('Tested feature width metadata missing')
    from .model_variants import helper_sha256
    if artifact.get('feature_override_helper_sha256')!=helper_sha256():raise ValueError('Canonical override helper source changed')
    from .inference import _pinning,_threshold
    pins,hypothesis,warnings=_pinning(artifact,artifact['feature'],False)
    if hypothesis or warnings:raise ValueError('Unvalidated hypothesis/pinning path unsupported')
    threshold,status=_threshold(artifact,None)
    if status!='stored_empirical_threshold':raise ValueError('No stored fixed threshold; heuristic fallback prohibited')
    return pins,threshold


def current_identities(feature,pins,duration):
    from . import features,feature_dispatch
    from unittest.mock import patch
    if feature=='multi_encoder_qwen':
        from .extended_features import runtime_provenance
        return runtime_provenance(duration,pins)
    if feature=='qwen_encoder':
        from .mlx_features import identity
        return [identity(duration,pins)]
    if feature in UNSUPPORTED:raise ValueError('Unsupported hypothesis/manual encoder path')
    names={'multi_encoder':('xlsr','wavlm','whisper'),'acoustic_xlsr':('acoustic','xlsr')}.get(feature,(feature,))
    result=[]
    for name in names:
        # Exercise actual ECAPA optional-version dispatcher metadata hook, with
        # the core extraction function replaced by a literal identity probe.
        with patch.object(features,'build_features',side_effect=lambda *a,**k:features._identity(name)):
            result.append(feature_dispatch.build_features([],name,Path('.artifacts/features')))
    return result


def worker(freeze_file,*,allocated_model=False,allocation_tag=''):
    if not allocated_model or not allocation_tag.strip():raise ValueError('Explicit root model allocation/tag required before challenge execution')
    if os.environ.get('HF_HUB_OFFLINE')!='1' or os.environ.get('TRANSFORMERS_OFFLINE')!='1':raise ValueError('Offline staged weights required')
    value,rows=validate_freeze(freeze_file)
    if not value['forecast']['passed']:raise ValueError('Whole-cohort resource forecast is blocked; do not subset')
    from .inference import load_detector,_probabilities
    from .model_variants import scoped_feature_models
    artifact,actual=load_detector(value['artifact'])
    if actual!=value['artifact_sha256']:raise ValueError('Detector bytes changed at loading')
    with scoped_feature_models(value['recipe']['feature_model_overrides'],10),execution_scope(value['recipe'],True,True,allocation_tag):
        pins,threshold=validate_artifact(artifact,value['artifact_expected'])
        if pins!=value['recipe']['feature_revisions']:raise ValueError('Exact chosen artifact model pins differ')
        if float(artifact['duration'])!=10 or current_identities(artifact['feature'],pins,10)!=artifact['feature_identities']:
            raise ValueError('Feature runtime/source/version drift before challenge encoding')
        from .extended_features import build_features
        from .runner import inference_records
        t=time.monotonic();matrix,ids=build_features(inference_records(rows),artifact['feature'],Path('.artifacts/features'))
        feature_seconds=time.monotonic()-t
        if ids!=[r['id'] for r in rows] or matrix.shape!=(830,artifact.get('feature_width')):
            raise ValueError('Challenge feature width/order differs from frozen artifact')
        import numpy as np
        t=time.monotonic();p=np.asarray([_probabilities(artifact,matrix[i:i+1])[0] for i in range(len(rows))]);predict_seconds=time.monotonic()-t
    from .metrics import detection_metrics,deployed_detection_metrics,bootstrap_f1
    truth=np.asarray([LABELS.index(row['label']) for row in rows]);speakers=[row['speaker_id'] for row in rows]
    result={'schema':'chosen-national-voxforge-result-v1','status':'completed','code_commit':revision(),'freeze_sha256':sha(freeze_file),
            'artifact_sha256':actual,'allocation_tag':allocation_tag,'whole_cohort_clips':830,'accounts':92,'pt_PT_accounts':2,
            'calibration':'unchanged canonical artifact temperature','threshold':threshold,'policy_retrained':False,
            'closed_set_metrics':detection_metrics(truth,p,speakers,LABELS),
            'deployed_metrics':deployed_detection_metrics(truth,p,speakers,LABELS,threshold),
            'closed_set_interval':bootstrap_f1(truth,p,speakers,LABELS,n=1000,seed=42),
            'deployed_interval':bootstrap_f1(truth,p,speakers,LABELS,n=1000,seed=42,threshold=threshold),
            'feature_seconds':feature_seconds,'predict_seconds':predict_seconds,'selection_changed':False,
            'scope':'Exploratory external broad-variety source challenge; fixed confidence policy; not full silence/ASR product behavior'}
    aliases={g:f'account-{i:03d}' for i,g in enumerate(sorted(set(speakers)))}
    result['anonymous_predictions']=[{'row':i,'account':aliases[row['speaker_id']],'reference':row['label'],'probabilities':prob.tolist(),'accepted':bool(prob.max()>=threshold)} for i,(row,prob) in enumerate(zip(rows,p))]
    write_json(Path(freeze_file).parent/'result.json',result);return result


def run(freeze_file,*,allocated_model=False,allocation_tag='',commit=True):
    if not allocated_model or not allocation_tag.strip():raise ValueError('Separate explicit root model allocation/tag required')
    value,_=validate_freeze(freeze_file)
    if not value['forecast']['passed']:raise ValueError('No passed whole830 resource forecast')
    destination=Path(freeze_file).parent/'result.json'
    if destination.exists():raise FileExistsError('External challenge result exists; no automatic repeat/reselection')
    logs=Path('.artifacts/external-voxforge')/value['artifact_sha256'];logs.mkdir(parents=True,exist_ok=True)
    from .ecapa_study import supervise
    from unittest.mock import patch
    with patch.dict(os.environ,{'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PTDIALECT_DEVICE':'cpu','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4','VECLIB_MAXIMUM_THREADS':'4'}):
        guard=supervise([sys.executable,'-m','ptdialect.external_challenge','worker',str(freeze_file),'--allocated-model','--allocation-tag',allocation_tag],logs/'worker.log',3600)
    if guard['guard_status']!='completed' or not destination.exists():
        preserved=None
        if destination.exists():
            private_result=logs/'worker-aggregate.json';private_result.write_bytes(destination.read_bytes());preserved=sha(private_result)
        result={'status':guard['guard_status'] if guard['guard_status']!='completed' else 'failed','freeze_sha256':sha(freeze_file),
                'quality_scored':False,'error':'Whole830 evaluation incomplete; no partial-cohort quality or reselection','watchdog':guard,
                'private_worker_aggregate_sha256':preserved}
    else:result=json.loads(destination.read_text());result['watchdog']=guard
    write_json(destination,result)
    if commit:_commit([destination],'research(external): evaluate frozen national artifact on reserved VoxForge without reselection')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('freeze')
    for arg in ('deployment_choice','test_selection','canonical_test','training_manifest'):p.add_argument(arg)
    p.add_argument('--challenge',default='.artifacts/data/challenge-domain-voxforge.jsonl');p.add_argument('--cost-file',default='results/infrastructure/feature-costs.json');p.add_argument('--output-root',default='results/external-voxforge')
    for mode in ('run','worker'):
        p=sub.add_parser(mode);p.add_argument('freeze_file');p.add_argument('--allocated-model',action='store_true');p.add_argument('--allocation-tag',default='')
        if mode=='run':p.add_argument('--no-commit',action='store_true')
    args=vars(parser.parse_args());action=args.pop('action')
    if 'no_commit' in args:args['commit']=not args.pop('no_commit')
    if action=='freeze':result,path=freeze(**args);print(json.dumps({'freeze':str(path),'header_audit':result['header_audit'],'forecast':result['forecast']},indent=2))
    else:result=run(**args) if action=='run' else worker(**args);print(json.dumps({'status':result['status']}));sys.exit(0 if result['status']=='completed' else 2)


if __name__=='__main__':main()
