"""Construct an audited versioned TRAIN-only append; no audio decode or model."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from .benchmark import benchmark_identity,validate_isolation
from .io import digest,read_committed_json,read_jsonl,revision,utcnow,write_json
from .overlap_audit import normalized_common_voice_client as client,normalized_common_voice_clip as clip
from .training_growth_audit import CATEGORIES,PIN22,canonical_mapping,sha,account_keys


def write_prefixed(original,appended,output):
    original,output=Path(original),Path(output)
    if output.resolve()==original.resolve() or output.exists():raise FileExistsError('Versioned output must be new and different from original')
    prefix=original.read_bytes()
    if not prefix.endswith(b'\n'):raise ValueError('Original must end with a complete newline-terminated record')
    if any(row.get('split')!='train' for row in appended):raise ValueError('Every appended record must be TRAIN')
    tail=''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in appended).encode('utf-8')
    output.parent.mkdir(parents=True,exist_ok=True);temporary=output.with_name(output.name+'.part')
    if temporary.exists():raise FileExistsError('Partial augmentation exists; inspect before retry')
    temporary.write_bytes(prefix+tail)
    try:
        if temporary.read_bytes()[:len(prefix)]!=prefix or original.read_bytes()!=prefix:
            raise ValueError('Original byte prefix changed')
        rows=read_jsonl(temporary);validate_isolation(rows)
        temporary.replace(output)
    except Exception:
        temporary.unlink(missing_ok=True);raise
    return {'original_prefix_bytes':len(prefix),'original_prefix_sha256':hashlib.sha256(prefix).hexdigest(),
            'output_sha256':sha(output),'appended_ordered_id_digest':digest([row['id'] for row in appended])}


def build(data_root='.artifacts/data',audit_file='results/data/cv22-fine-training-growth.json',
          private_audit='.artifacts/data/cv22-growth-private.json',output='.artifacts/data/benchmark-regional-cv22-trainplus-v1.jsonl',
          evidence='results/data/cv22-trainplus-v1.json'):
    if Path(output).exists() or Path(evidence).exists():raise FileExistsError('Versioned output/evidence must not already exist')
    if Path(output).resolve()==Path(evidence).resolve():raise ValueError('Manifest and aggregate evidence paths must differ')
    root=Path(data_root);audit=read_committed_json(audit_file)
    if (audit['main_policy']!='B' or audit['policies']['B']['total']['accounts']!=14
            or audit['policies']['B']['total']['clips']!=26 or not audit['main_total_growth_trigger_at_least10accounts']):
        raise ValueError('This protocol requires the exact committed14-account/26-clip B audit')
    if sha(private_audit)!=audit['private_details_sha256']:raise ValueError('Private accepted-ID audit changed')
    mapping_path=Path('configs/taxonomy.cv22-mappings.json')
    if sha(mapping_path)!=audit['mapping_sha256']:raise ValueError('Canonical exact mapping changed')
    exact=canonical_mapping(json.loads(mapping_path.read_text()))
    original=root/'benchmark-regional.jsonl'
    if sha(original)!=audit['original_manifest_before_sha256'] or audit['original_manifest_after_sha256']!=audit['original_manifest_before_sha256']:
        raise ValueError('Original657-record benchmark changed')
    frozen={path.name for path in root.glob('benchmark*.jsonl')}
    if (root/'challenge-domain-voxforge.jsonl').exists():frozen.add('challenge-domain-voxforge.jsonl')
    recorded={name for name in audit['input_manifests'] if name.startswith('benchmark') or name=='challenge-domain-voxforge.jsonl'}
    if frozen!=recorded:raise ValueError('Frozen benchmark inventory changed; refresh global holdout audit')
    for relative,item in audit['input_manifests'].items():
        if sha(root/relative)!=item['sha256']:raise ValueError('An audited input manifest changed: '+relative)
    for release,item in audit['metadata'].items():
        if sha(root/f'common_voice_{release}_0/metadata/validated.tsv')!=item['sha256']:raise ValueError('Validated source metadata changed')
    admitted=json.loads(Path(private_audit).read_text())['policies']['B']['accepted']
    raw={row['id']:row for row in read_jsonl(root/'common_voice_22_0/manifest.regional_fine.raw.jsonl')}
    old=read_jsonl(original);old_accounts={client(row) for row in old};old_clips={clip(row) for row in old};old_hashes={row['audio_sha256'] for row in old}
    # Refresh actual byte exclusions against all snapshotted local CV17 pools
    # and every frozen dev/test row, plus the entire150-account CoVoST reserve.
    exclusion_keys=set();exclusion_clips=set();exclusion_hashes=set();checked_paths={}
    for name in audit['input_manifests']:
        is_frozen=name.startswith('benchmark') or name=='challenge-domain-voxforge.jsonl'
        is_covost=name=='covost2/manifest.translation-test.jsonl'
        for row in read_jsonl(root/name):
            if row.get('dataset')=='common-voice-17-pt' or is_covost or (is_frozen and row.get('split') in {'dev','test'}):
                exclusion_keys.update(account_keys(row))
                if clip(row):exclusion_clips.add(clip(row))
                path=row['path']
                if path not in checked_paths:checked_paths[path]=sha(path)
                if row.get('audio_sha256') and row['audio_sha256']!=checked_paths[path]:
                    raise ValueError('Original/protected actual audio bytes changed')
                exclusion_hashes.add(checked_paths[path])
    additions=[]
    for entry in admitted:
        row=dict(raw[entry['id']]);account=client(row)
        if (account!=entry['publisher_client'] or row['recording_id']!=entry['recording_id'] or row['label']!=entry['label']
                or row['audio_sha256']!=entry['audio_sha256'] or sha(row['path'])!=entry['audio_sha256']
                or account in old_accounts or clip(row) in old_clips or row['audio_sha256'] in old_hashes
                or account_keys(row)&exclusion_keys or clip(row) in exclusion_clips or row['audio_sha256'] in exclusion_hashes
                or exact.get(row['original_accent'])!=row['label'] or row['source_revision']!=PIN22 or row['duration']<3
                or not row['label_provenance'].startswith('self_report:') or not row['license'].startswith('CC0-1.0')):
            raise ValueError('Accepted original source/account/clip/hash/provenance changed')
        row['split']='train';row['augmentation_policy']='CV22-fine-task-new-B-global-holdouts-v1'
        additions.append(row)
    additions.sort(key=lambda row:(row['label'],hashlib.sha256(('cv22-train-growth-v1:'+row['id']).encode()).hexdigest()))
    if len(additions)!=26 or len({client(row) for row in additions})!=14 or max(Counter(client(row) for row in additions).values())>20:
        raise ValueError('Augmentation account/clip cap differs from audit')
    combined=old+additions;validate_isolation(combined)
    if len({row['id'] for row in combined})!=683 or Counter(row['split'] for row in combined)!=Counter(train=442,dev=142,test=99):
        raise ValueError('Expected683 rows with442/142/99 unchanged split totals')
    for split,groups in (('train',50),('dev',13),('test',13)):
        if len({client(row) for row in combined if row['split']==split})!=groups:raise ValueError('Expected original/new group totals changed')
    verification=write_prefixed(original,additions,output)
    written=read_jsonl(output)
    if written!=combined or sha(original)!=audit['original_manifest_before_sha256']:raise ValueError('Final augmentation/prefix validation failed')
    def split_digest(rows,split):return digest([row['id'] for row in rows if row['split']==split])
    result={'schema':'cv22-fine-trainonly-append-v1','created_at':utcnow(),'code_commit':revision(),'source_sha256':sha(__file__),
            'protocol_sha256':sha('docs/data/CV22_TRAIN_AUGMENTATION_PROTOCOL.md'),'audit_sha256':sha(audit_file),
            'private_audit_sha256':sha(private_audit),'source_revision':PIN22,'verification':verification,
            'refreshed_original_and_holdout_unique_audio_checks':len(checked_paths),
            'original_records':657,'appended_train_records':26,'appended_train_accounts':14,'total_records':683,
            'original_benchmark_identity':benchmark_identity(old),'augmented_benchmark_identity':benchmark_identity(written),
            'split_clips':dict(Counter(row['split'] for row in written)),
            'split_groups':{split:len({client(row) for row in written if row['split']==split}) for split in ('train','dev','test')},
            'per_label_additions':{label:{'accounts':len({client(row) for row in additions if row['label']==label}),
                                         'clips':sum(row['label']==label for row in additions)} for label in sorted(CATEGORIES.values())},
            'dev_ordered_id_digest':split_digest(written,'dev'),'original_dev_ordered_id_digest':split_digest(old,'dev'),
            'test_ordered_id_digest':split_digest(written,'test'),'original_test_ordered_id_digest':split_digest(old,'test'),
            'full_label_training_rows_original':416,'full_label_training_rows_augmented':442,'comparison_label_fraction':1.,
            'model_run':False,'waveform_decoded':False,'quality_scored':False,'test_waveforms_decoded':False,
            'protected_test_audio_bytes_hashed_for_isolation':True,'test_quality_scored':False,
            'primary_eligibility_promoted':False,'original_657_byte_prefix_preserved':True,
            'limitations':['Only2.39 cropped minutes; many one-clip accounts.','Original dev/test2/3accounts per label unchanged.','Supplied labels remain self-report; no new community or primary threshold supported.','Matched comparison requires separately frozen recipes and explicit compute allocation; original selection cannot be reused with new identity.']}
    write_json(evidence,result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data-root',default='.artifacts/data');parser.add_argument('--audit-file',default='results/data/cv22-fine-training-growth.json');parser.add_argument('--private-audit',default='.artifacts/data/cv22-growth-private.json');parser.add_argument('--output',default='.artifacts/data/benchmark-regional-cv22-trainplus-v1.jsonl');parser.add_argument('--evidence',default='results/data/cv22-trainplus-v1.json');result=build(**vars(parser.parse_args()));print(json.dumps({key:result[key] for key in ('total_records','split_clips','split_groups','original_657_byte_prefix_preserved','quality_scored')},indent=2))
