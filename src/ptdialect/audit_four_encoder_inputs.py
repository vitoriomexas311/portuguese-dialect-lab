"""Read existing cache tensors/heads; optional training-only legacy head replay, no audio/encoders."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import joblib
import numpy as np
from .benchmark import balanced_subset,DataError
from .four_encoder import FourEncoderFusion
from .io import digest,read_jsonl,utcnow,write_json
from .runner import labeled_pool_split


def difference(a,b):
    delta=np.abs(np.asarray(a,dtype=float)-np.asarray(b,dtype=float))
    return dict(maximum=float(delta.max()),mean=float(delta.mean()),rms=float(np.sqrt(np.mean(delta**2))),
                exactly_equal_rows=int(np.all(delta==0,axis=1).sum()) if delta.ndim==2 else None)


def load_cached(records,identity,cache):
    rows=[];keys=[]
    for record in records:
        segment=json.dumps({'start':record.get('start',0),'end':record.get('end')},sort_keys=True)
        key=hashlib.sha256((json.dumps(identity,sort_keys=True)+record['audio_sha256']+segment).encode()).hexdigest()
        path=Path(cache)/(key+'.npz')
        if not path.exists():raise DataError('Required exact cache missing; no extraction fallback: '+key)
        if json.loads(path.with_suffix('.json').read_text())!=identity:raise DataError('Cache sidecar does not match exact recorded identity')
        with np.load(path,allow_pickle=False) as stored:row=stored['features']
        if row.ndim!=1 or row.dtype!=np.float32 or not np.isfinite(row).all():raise DataError('Invalid trusted cached vector')
        rows.append(row);keys.append(key)
    return np.stack(rows),dict(rows=len(rows),keys_digest=digest(keys))


def saved_probabilities(run,records):
    mapping={row['id_hash']:row for row in run['predictions']}
    return np.asarray([mapping[digest(r['id'])[:20]]['probabilities'] for r in records],dtype=float)


def head_difference(a,b):
    return dict(scaler={name:difference(getattr(a.scaler_,name),getattr(b.scaler_,name)) for name in ('mean_','scale_','var_')},
        estimator={name:difference(getattr(a.model_,name),getattr(b.model_,name)) for name in ('coef_','intercept_')},
        iterations=[a.model_.n_iter_.tolist(),b.model_.n_iter_.tolist()],
        samples=[int(a.scaler_.n_samples_seen_),int(b.scaler_.n_samples_seen_)],
        differing_parameters=[key for key in a.model_.get_params() if a.model_.get_params()[key]!=b.model_.get_params()[key]])


def audit(manifest,d27_path,d37_path,d38_path,cache,output):
    paths=[Path(value) for value in (d27_path,d37_path,d38_path)]
    runs=[json.loads(path.read_text()) for path in paths]
    if [r['method_id'] for r in runs]!=['D27','D37','D38'] or any(r['status']!='completed' or r['evaluation_split']!='dev' for r in runs):
        raise DataError('Completed explicit dev source runs required')
    target=runs[-1];labels=target['labels'];records=read_jsonl(manifest)
    train=balanced_subset([r for r in records if r['split']=='train' and r['label'] in labels],150,seed=42)
    labeled,_=labeled_pool_split(train,.8,42)
    evaluation=balanced_subset([r for r in records if r['split']=='dev' and r['label'] in labels],50,seed=42)
    for run in runs:
        if (run['seed']!=42 or run['labeled_fraction']!=.8 or run['condition_seconds']!=10 or
            run['training_digest']!=digest([r['id'] for r in labeled]) or run['evaluation_digest']!=digest([r['id'] for r in evaluation]) or run['labels']!=labels):
            raise DataError('Manifest/saved training/evaluation units or recipe differ')
    artifacts=[joblib.load(run['model_artifact']) for run in runs]
    legacy_heads=artifacts[0]['estimator'].models_+[artifacts[1]['estimator']]
    current_heads=artifacts[2]['estimator'].models_
    legacy_ids={item['feature']:item for run in runs[:2] for item in run['feature_identities']}
    current_ids={item['feature']:item for item in target['feature_identities']}
    names=('xlsr','wavlm','whisper','qwen_encoder');old_train=[];old_eval=[];new_train=[];new_eval=[];components=[]
    for index,name in enumerate(names):
        a,b=legacy_ids[name],current_ids[name]
        if a['model_id']!=b['model_id'] or a['revision']!=b['revision']:raise DataError('Component checkpoint differs')
        old_t,old_tc=load_cached(labeled,a,cache);new_t,new_tc=load_cached(labeled,b,cache)
        old_e,old_ec=load_cached(evaluation,a,cache);new_e,new_ec=load_cached(evaluation,b,cache)
        old_train.append(old_t);new_train.append(new_t);old_eval.append(old_e);new_eval.append(new_e)
        original,current=legacy_heads[index],current_heads[index]
        components.append(dict(feature=name,identity_differences={key:dict(legacy=a.get(key),current=b.get(key)) for key in set(a)|set(b) if a.get(key)!=b.get(key)},
            raw_training_tensor_difference=difference(old_t,new_t),raw_evaluation_tensor_difference=difference(old_e,new_e),
            standardized_eval_difference_with_legacy_scaler=difference(original.scaler_.transform(old_e),original.scaler_.transform(new_e)),
            fitted_head_differences=head_difference(original,current),
            legacy_head_input_only_probability_drift=difference(original.predict_proba(old_e),original.predict_proba(new_e)),
            refit_head_probability_drift_on_identical_current_inputs=difference(original.predict_proba(new_e),current.predict_proba(new_e)),
            legacy_scaler_minimum_scale=float(original.scaler_.scale_.min()),
            cache_provenance=dict(legacy_train=old_tc,current_train=new_tc,legacy_eval=old_ec,current_eval=new_ec)))
    y=np.asarray([labels.index(r['label']) for r in labeled],dtype=int)
    # Explicitly authorized cheap train-only replay, using IDENTICAL cached legacy tensors.
    replay=FourEncoderFusion(len(labels),42).fit(np.concatenate(old_train,axis=1),y)
    replay_p=replay.predict_proba(np.concatenate(old_eval,axis=1))
    legacy_component_p=[head.predict_proba(values) for head,values in zip(legacy_heads,old_eval)]
    current_component_p=[head.predict_proba(values) for head,values in zip(current_heads,new_eval)]
    prior_vote=.75*np.mean(legacy_component_p[:3],axis=0)+.25*legacy_component_p[3]
    recorded_vote=.75*saved_probabilities(runs[0],evaluation)+.25*saved_probabilities(runs[1],evaluation)
    current_vote=np.mean(current_component_p,axis=0)
    report=dict(status='completed_correctness_audit',generated_at=utcnow(),
        analysis_code_commit=subprocess.check_output(['git','-C',str(Path(__file__).resolve().parents[2]),'rev-parse','HEAD'],text=True).strip(),
        analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Reads exact saved tensors and trusted classifier heads only; one explicitly authorized train-only legacy-tensor head replay; no audio/encoder/test access or parameter search',
        source_runs=[dict(run_id=r['run_id'],path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),code_commit=r['code_commit']) for p,r in zip(paths,runs)],
        training_clips=len(labeled),evaluation_clips=len(evaluation),labels=labels,components=components,
        original_saved_predictions_reproduced_by_original_heads=difference(prior_vote,recorded_vote),
        current_saved_predictions_reproduced_by_current_heads=difference(current_vote,saved_probabilities(target,evaluation)),
        identical_legacy_tensor_replay=dict(probability_difference_from_prior_vote=difference(replay_p,prior_vote),
            probability_difference_from_recorded_vote=difference(replay_p,recorded_vote),
            argmax_mismatches=int(np.sum(replay_p.argmax(1)!=recorded_vote.argmax(1))),
            per_head=[head_difference(replay.models_[i],legacy_heads[i]) for i in range(4)]),
        cautions=['Original strict current-input verification failure remains unchanged.',
                  'Observed input and optimizer sensitivity do not establish a threading/processor/kernel cause.',
                  'Legacy cache identity did not record CPU thread count; no encoder thread probe was performed.',
                  'A head replay on identical legacy tensors is a correctness audit, not new independent validation or a replacement score.'])
    write_json(output,report)
    print(json.dumps(dict(output=str(output),replay_difference=report['identical_legacy_tensor_replay']['probability_difference_from_recorded_vote'],
        component_raw_max={row['feature']:row['raw_evaluation_tensor_difference']['maximum'] for row in components}),indent=2))
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','d27-path','d37-path','d38-path','cache','output'):parser.add_argument('--'+name,required=True)
    audit(**vars(parser.parse_args()))


if __name__=='__main__':main()
