"""Aggregate-only CoVoST source custody; no model, predictions or text output."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path

from ptdialect.asr_study import study_identity
from ptdialect.benchmark import benchmark_identity,balanced_subset,validate_isolation
from ptdialect.io import digest,read_jsonl,revision,utcnow,write_json


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def info(rows):
    duration=[float(r['duration']) for r in rows]
    return {'rows':len(rows),'contributor_groups':len({r['speaker_id'] for r in rows}),
            'benchmark_identity':benchmark_identity(rows),'study_identity':study_identity(rows),
            'sorted_id_digest':digest(sorted(r['id'] for r in rows)),
            'native_ordered_id_digest':digest([r['id'] for r in rows]),
            'duration_min_seconds':min(duration) if duration else None,'duration_max_seconds':max(duration) if duration else None,
            'pt_reference_complete':sum(isinstance(r.get('text'),str) and bool(r['text'].strip()) for r in rows),
            'english_reference_complete':sum(isinstance(r.get('english'),str) and bool(r['english'].strip()) for r in rows),
            'english_provenance_complete':sum(bool(r.get('english_provenance')) for r in rows),
            'split_counts':dict(Counter(r['split'] for r in rows))}


def run(root,output):
    root=Path(root);full_path=root/'manifest.translation-study.jsonl';dev_path=root/'manifest.translation-dev.jsonl'
    before={str(p.name):sha(p) for p in (full_path,dev_path)}
    full,view=read_jsonl(full_path),read_jsonl(dev_path);validate_isolation(full);validate_isolation(view)
    eligible=[r for r in full if r['split']=='test' and 3<=float(r['duration'])<=10]
    ordered=balanced_subset(eligible,10000,seed=42)
    dev=[r for r in full if r['split']=='dev']
    if (len(full),len(dev),len(eligible),len(view))!=(150,50,100,50):raise ValueError('Expected frozen150=50DEV+100eligibleTEST and50-row dev view')
    if {r['id'] for r in dev}!={r['id'] for r in view}:raise ValueError('Development view membership differs')
    by_id={r['id']:r for r in dev}
    if any(r!=by_id[r['id']] for r in view):raise ValueError('Development view metadata/references differ')
    if {r['speaker_id'] for r in dev}&{r['speaker_id'] for r in eligible}:raise ValueError('Development/test contributor overlap')
    after={str(p.name):sha(p) for p in (full_path,dev_path)}
    if before!=after:raise ValueError('Original input bytes changed')
    result={'schema':'translation-study-custodian-v1','created_at':utcnow(),'code_commit':revision(),'source_sha256':sha(__file__),
            'identity_implementation_sha256':sha(Path(__file__).resolve().parents[1]/'src/ptdialect/asr_study.py'),
            'full_manifest_sha256':before[full_path.name],'dev_view_sha256':before[dev_path.name],
            'full150':info(full),'test100_3to10seconds':info(eligible),
            'test100_balanced_subset_limit10000_seed42':{**info(ordered),'ordered_id_digest':digest([r['id'] for r in ordered]),'selection':'balanced_subset(test3to10s,10000,seed42)'},
            'dev50_view':info(view),'dev50_membership_matches_full':True,'dev50_all_fields_match_full':True,
            'inputs_before_sha256':before,'inputs_after_sha256':after,'input_bytes_unchanged':True,
            'predictions_read':False,'quality_evaluated':False,'reference_text_published':False,'audio_opened':False,'model_run':False,
            'scope':'Source-data identity/custody only; no model/policy selection or quality claim.'}
    write_json(output,result)
    print({'output':str(output),'full_sha256':before[full_path.name],'test_rows':len(eligible),'test_groups':len({r['speaker_id'] for r in eligible}),'ordered_test_digest':digest([r['id'] for r in ordered])})
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',required=True);parser.add_argument('--output',default='results/data/covost-study-custodian.json');args=parser.parse_args();run(args.root,args.output)
