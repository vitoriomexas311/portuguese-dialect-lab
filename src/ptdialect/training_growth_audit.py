"""Read-only cached CV22 training-growth audit; no waveform decoder/model."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re

from .io import read_jsonl,revision,utcnow,write_json
from .overlap_audit import normalized_common_voice_client as client,normalized_common_voice_clip as clip

CATEGORIES={'br_carioca':'pt-BR-rio_janeiro','br_minas_gerais':'pt-BR-minas_gerais',
            'br_paulistano':'pt-BR-sao_paulo','br_sao_paulo_interior':'pt-BR-interior_sp','br_northeastern':'pt-BR-nordeste'}
PIN22='ae911de250fe9375d08e2daa2105b671d659d446'


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):value.update(chunk)
    return value.hexdigest()


def account_keys(row):
    keys={str(row[k]) for k in ('speaker_id','recording_id') if row.get(k)}
    for field in ('speaker_id','recording_id'):
        normalized=client({**row,'speaker_id':row.get(field,'')})
        if normalized:keys.add('publisher-client:'+normalized)
    return keys


def canonical_mapping(config):
    result={}
    for category,label in CATEGORIES.items():
        for text in config['classes'][category]['descriptions']:
            if text in result and result[text]!=label:raise ValueError('Conflicting exact-description mapping')
            result[text]=label
    return result


def read_metadata(path,exact):
    accounts=set();clips=set();labels=defaultdict(set);variants=defaultdict(set);counts=Counter()
    with Path(path).open(encoding='utf-8') as stream:
        for row in csv.DictReader(stream,delimiter='\t',quoting=csv.QUOTE_NONE):
            counts['rows']+=1;account=row.get('client_id','');filename=row.get('path','')
            if not re.fullmatch('[0-9a-f]{128}',account or ''):counts['invalid_account_rows']+=1;continue
            accounts.add(account);clips.add(Path(filename).stem)
            if row.get('accents') in exact:labels[account].add(exact[row['accents']])
            if row.get('variant'):variants[account].add(row['variant'])
    return accounts,clips,labels,variants,dict(counts)


def choose_candidates(rows,rejections,max_clips=20):
    """Reject entire flagged accounts; hash-order unique audio per account."""
    grouped=defaultdict(list)
    for row in rows:
        if not rejections.get(client(row)):grouped[client(row)].append(row)
    selected=[]
    for account,items in sorted(grouped.items()):
        seen=set()
        for row in sorted(items,key=lambda r:hashlib.sha256(('cv22-train-growth-v1:'+r['id']).encode()).hexdigest()):
            key=row['actual_audio_sha256']
            if key not in seen and len(seen)<max_clips:selected.append(row);seen.add(key)
    return selected


def aggregate(rows):
    return {'accounts':len({client(row) for row in rows}),'clips':len(rows),
            'original_audio_seconds':sum(row['duration'] for row in rows),
            'first10s_audio_seconds':sum(min(10,row['duration']) for row in rows)}


def run(data_root,output,private):
    root=Path(data_root);original=root/'benchmark-regional.jsonl';before=sha(original)
    raw_path=root/'common_voice_22_0/manifest.regional_fine.raw.jsonl'
    mapping_path=Path('configs/taxonomy.cv22-mappings.json');config=json.loads(mapping_path.read_text());exact=canonical_mapping(config)
    old=read_jsonl(original);raw=read_jsonl(raw_path)
    if len(old)!=657 or len(raw)!=669:raise ValueError('Frozen/raw input counts changed; audit version required')
    if config['revision']!=PIN22:raise ValueError('CV22 mapping/source revision changed')
    frozen_paths=sorted(root.glob('benchmark*.jsonl'))
    if (root/'challenge-domain-voxforge.jsonl').exists():frozen_paths.append(root/'challenge-domain-voxforge.jsonl')
    cv17_paths=sorted((root/'common_voice_17_0').glob('manifest*.jsonl'))
    all_paths=list(dict.fromkeys([original,raw_path,*frozen_paths,*cv17_paths,
                                 root/'common_voice_22_0/manifest.regional_broad.raw.jsonl',root/'common_voice_22_0/manifest.hierarchical_mixed.raw.jsonl',
                                 root/'covost2/manifest.translation-test.jsonl']))
    manifest_rows={str(path):read_jsonl(path) for path in all_paths}
    original_pool=[row for path,rows in manifest_rows.items() for row in rows if row.get('dataset')=='common-voice-17-pt']
    # Deduplicate source rows only for exclusion set construction, not support counts.
    original_pool=list({(row['id'],row['path']):row for row in original_pool}.values())
    protected=[]
    for path in frozen_paths:
        protected.extend(row for row in manifest_rows[str(path)] if row.get('split') in {'dev','test'})
    covost=manifest_rows[str(root/'covost2/manifest.translation-test.jsonl')]
    if len({client(row) for row in covost})!=150:raise ValueError('All150 reserved CoVoST contributors required')
    protected.extend(covost)
    known_cv22_train=[row for path in frozen_paths for row in manifest_rows[str(path)] if row.get('dataset')=='common-voice-22-pt' and row.get('split')=='train']
    hashes={}
    for row in [*original_pool,*protected,*raw]:
        path=Path(row['path'])
        if str(path) not in hashes:hashes[str(path)]=sha(path) if path.is_file() and path.stat().st_size else None
    original_hashes={hashes[row['path']] for row in original_pool if hashes.get(row['path'])}
    protected_hashes={hashes[row['path']] for row in protected if hashes.get(row['path'])}
    protected_keys=set().union(*(account_keys(row) for row in protected))
    protected_clips={clip(row) for row in protected if clip(row)}
    original_clips={clip(row) for row in original_pool if clip(row)}
    for row in [*original_pool,*protected]:
        if row.get('audio_sha256') and row['audio_sha256']!=hashes.get(row['path']):
            raise ValueError('An original/protected supplied audio hash differs from local bytes')
    policy_accounts={'A':{client(row) for row in old},'B':{client(row) for row in original_pool}}
    labels_by_account=defaultdict(set);variants_by_account=defaultdict(set)
    metadata_facts={};metadata_paths=[];cv17_metadata_accounts=set();cv17_metadata_clips=set()
    for release,count in (('17',152647),('22',159315)):
        path=root/f'common_voice_{release}_0/metadata/validated.tsv';metadata_paths.append(path)
        accounts,clips,labels,variants,facts=read_metadata(path,exact)
        if facts['rows']!=count:raise ValueError('Cached official validated metadata count mismatch')
        metadata_facts[release]={**facts,'accounts':len(accounts),'clip_keys':len(clips),'sha256':sha(path)}
        if release=='17':cv17_metadata_accounts=accounts;cv17_metadata_clips=clips
        for account,values in labels.items():labels_by_account[account].update(values)
        for account,values in variants.items():variants_by_account[account].update(values)
    policy_accounts['C']=policy_accounts['B']|cv17_metadata_accounts
    mixed={account for account,labels in labels_by_account.items() if len(labels)>1}
    incompatible={account for account,variants in variants_by_account.items() if 'Portuguese (Portugal)' in variants and labels_by_account.get(account)}
    hash_labels=defaultdict(set);clip_labels=defaultdict(set);candidate_hash_accounts=defaultdict(set)
    for rows in manifest_rows.values():
        for row in rows:
            if row.get('label') in CATEGORIES.values():
                path=row['path'];h=hashes.get(path) or row.get('audio_sha256')
                if h:hash_labels[h].add(row['label'])
                c=clip(row)
                if c:clip_labels[c].add(row['label'])
    for row in raw:
        if hashes.get(row['path']):candidate_hash_accounts[hashes[row['path']]].add(client(row))
    cross_account={account for accounts in candidate_hash_accounts.values() if len(accounts)>1 for account in accounts}
    common=defaultdict(set);expanded=[]
    for row in raw:
        account=client(row);reasons=common[account];h=hashes.get(row['path']);c=clip(row)
        if not account:reasons.add('unrecognized_publisher_account_key')
        if exact.get(row.get('original_accent'))!=row.get('label'):reasons.add('exact_label_mapping_mismatch')
        if row.get('label') not in CATEGORIES.values() or not str(row.get('label_provenance','')).startswith('self_report:'):reasons.add('invalid_fine_label_provenance')
        if row.get('source_revision')!=PIN22 or not str(row.get('license','')).startswith('CC0-1.0'):reasons.add('source_pin_or_rights_mismatch')
        if not isinstance(row.get('duration'),(int,float)) or not math.isfinite(row['duration']) or row['duration']<3:reasons.add('supplied_duration_below3_or_invalid')
        if not h or row.get('audio_sha256')!=h:reasons.add('missing_or_mismatched_audio_bytes')
        if account in mixed:reasons.add('multiple_canonical_fine_labels_in_supplied_metadata')
        if account in incompatible:reasons.add('explicit_incompatible_national_variant')
        if account in cross_account:reasons.add('same_candidate_audio_has_multiple_accounts')
        if h and len(hash_labels[h])>1:reasons.add('contradictory_fine_labels_on_audio_key')
        if c and len(clip_labels[c])>1:reasons.add('contradictory_fine_labels_on_clip_key')
        # Per-account rejection is deliberately conservative: one conflicting or
        # protected supplied key disqualifies the account, not just that clip.
        if h in original_hashes:reasons.add('audio_present_in_local_original_cv17_pool')
        if c in original_clips:reasons.add('clip_key_present_in_local_original_cv17_pool')
        if h in protected_hashes:reasons.add('protected_global_holdout_audio')
        if c in protected_clips:reasons.add('protected_global_holdout_clip_key')
        if account_keys(row)&protected_keys:reasons.add('protected_global_holdout_account_or_session_key')
        expanded.append({**row,'actual_audio_sha256':h})
    accepted={};policy_details={};private_rows={}
    for policy,excluded in policy_accounts.items():
        reject={account:set(reasons) for account,reasons in common.items()}
        for row in raw:
            if client(row) in excluded:reject.setdefault(client(row),set()).add('account_in_policy_original_cv17_set')
            if policy=='C' and clip(row) in cv17_metadata_clips:
                reject.setdefault(client(row),set()).add('clip_key_present_in_full_cv17_metadata')
        chosen=choose_candidates(expanded,reject);accepted[policy]=chosen
        reasons=Counter(reason for account,values in reject.items() for reason in values)
        policy_details[policy]={'total':aggregate(chosen),'per_label':{label:aggregate([r for r in chosen if r['label']==label]) for label in sorted(CATEGORIES.values())},
                                'excluded_account_reason_counts_nonexclusive':dict(reasons),'exclusion_accounts':len(excluded),
                                'accepted_accounts_seen_in_existing_cv22_training':len({client(row) for row in chosen}&{client(row) for row in known_cv22_train}),
                                'accepted_accounts_seen_in_full_cv17_metadata':len({client(row) for row in chosen}&cv17_metadata_accounts),
                                'accepted_clip_keys_seen_in_full_cv17_metadata':sum(clip(row) in cv17_metadata_clips for row in chosen)}
        private_rows[policy]={'accepted':[{'id':row['id'],'publisher_client':client(row),'recording_id':row['recording_id'],'label':row['label'],'audio_sha256':row['actual_audio_sha256']} for row in chosen],
                              'rejected_accounts':[{'publisher_client':account,'reasons':sorted(values)} for account,values in reject.items() if values]}
    original_support={}
    for label in sorted(CATEGORIES.values()):
        rows=[row for row in old if row['label']==label]
        original_support[label]={'total_accounts':len({client(row) for row in rows}),
                                  'split_groups':{split:len({client(row) for row in rows if row['split']==split}) for split in ('train','dev','test')},
                                  'split_clips':dict(Counter(row['split'] for row in rows))}
    write_json(private,{'input_manifest_sha256':before,'policies':private_rows})
    if sha(original)!=before:raise ValueError('Original benchmark bytes changed during read-only audit')
    result={'schema':'cv22-fine-training-growth-audit-v1','created_at':utcnow(),'code_commit':revision(),'source_sha256':sha(__file__),
            'protocol_sha256':sha('docs/data/CV22_TRAIN_GROWTH_PROTOCOL.md'),'original_manifest_before_sha256':before,'original_manifest_after_sha256':sha(original),
            'original_records':len(old),'candidate_raw_records':len(raw),'candidate_raw_accounts':len({client(row) for row in raw}),
            'source_pin':PIN22,'mapping_sha256':sha(mapping_path),'metadata':metadata_facts,
            'input_manifests':{str(path.relative_to(root)):{'records':len(manifest_rows[str(path)]),'sha256':sha(path)} for path in all_paths},
            'protected_global_holdout_accounts':len({client(row) for row in protected if client(row)}),
            'reserved_covost_accounts':150,'original_local_audio_hashes_checked':len(original_hashes),'global_holdout_audio_hashes_checked':len(protected_hashes),
            'original_support':original_support,'policies':policy_details,'main_policy':'B','main_total_growth_trigger_at_least10accounts':policy_details['B']['total']['accounts']>=10,
            'private_details_sha256':sha(private),'benchmark_created':False,'scored_experiment_run':False,'waveform_decoded':False,'model_run':False,
            'limitations':['Publisher account/session keys are not verified unique people; no identity linking/voice matching.','Byte hashes cover locally retained original pools and protected holdout audio, not every unextracted original archive MP3.','Cross-release same-source/read-speech confounding remains; all original dev/test support is unchanged.','Adding training accounts does not satisfy primary minimum dev/test group requirements or add worldwide targets.']}
    write_json(output,result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data-root',default='.artifacts/data');parser.add_argument('--output',default='results/data/cv22-fine-training-growth.json');parser.add_argument('--private',default='.artifacts/data/cv22-growth-private.json');args=parser.parse_args();r=run(args.data_root,args.output,args.private);print(json.dumps({'policies':r['policies'],'benchmark_created':False},indent=2))
