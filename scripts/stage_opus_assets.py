"""Two-phase public-token-free staging of the exact frozen OPUS checkpoint. No ML imports."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
from datetime import datetime,timezone

from huggingface_hub import HfApi,hf_hub_download,snapshot_download

REPO='Helsinki-NLP/opus-mt-ROMANCE-en'
REVISION='e9ca9975e3972afd80732f08ce01d3a1339f47f8'


def digests(path):
    path=Path(path);sha=hashlib.sha256();blob=hashlib.sha1()
    blob.update(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            sha.update(block);blob.update(block)
    return sha.hexdigest(),blob.hexdigest()


def committed(path):
    path=Path(path);relative=path.resolve().relative_to(Path.cwd().resolve())
    data=subprocess.check_output(['git','show',f'HEAD:{relative.as_posix()}'])
    if data!=path.read_bytes():raise ValueError('Preparation code/asset plan must match committed HEAD before network staging')
    return data


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError('Use a fresh metadata report; HF content cache itself is reusable')
    path.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')


def model_info():
    info=HfApi(token=False).model_info(REPO,revision=REVISION,files_metadata=True,token=False,timeout=30)
    if info.sha!=REVISION:raise ValueError('Resolved OPUS model revision differs from the frozen plan')
    files=[{'name':s.rfilename,'bytes':s.size,'git_blob_id':s.blob_id,
            'lfs_sha256':s.lfs.sha256 if s.lfs else None} for s in info.siblings]
    return info,sorted(files,key=lambda r:r['name'])


def audit(output):
    committed(__file__)
    info,files=model_info()
    card=Path(hf_hub_download(REPO,'README.md',revision=REVISION,token=False))
    declared=info.card_data.to_dict() if info.card_data else {}
    if declared.get('license') not in {'apache-2.0','mit','cc-by-4.0'}:
        raise ValueError('Unknown/missing checkpoint-card license; audit before staging weights')
    result={'kind':'public OPUS asset plan','status':'audited_before_weight_download','repository':REPO,
            'revision':REVISION,'revision_kind':'huggingface_git_commit','token':False,
            'preparation_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'preparation_source_sha256':digests(__file__)[0],'files':files,
            'card_metadata':declared,'card_sha256':digests(card)[0],
            'card_url':f'https://huggingface.co/{REPO}/blob/{REVISION}/README.md',
            'scope':'All published repository files, including complete config/tokenizer/weight assets; no neural model/tokenizer load',
            'weight_download_invoked':False,'model_loaded':False,'tokenizer_loaded':False,'inference_run':False,
            'created_at':datetime.now(timezone.utc).isoformat()}
    write(output,result);return result


def download(plan_file,output):
    committed(__file__);plan=json.loads(committed(plan_file))
    if plan.get('repository')!=REPO or plan.get('revision')!=REVISION or plan.get('token') is not False:
        raise ValueError('Asset plan is not the public frozen OPUS revision')
    if plan['preparation_source_sha256']!=digests(__file__)[0]:raise ValueError('Staging implementation changed after audit')
    _,files=model_info()
    if files!=plan['files']:raise ValueError('Immutable publisher file metadata differs from the committed plan')
    started=time.monotonic()
    root=Path(snapshot_download(REPO,revision=REVISION,token=False,max_workers=2))
    verified=[]
    for entry in files:
        path=root/entry['name'];sha,blob=digests(path)
        if path.stat().st_size!=entry['bytes'] or (entry['lfs_sha256'] and sha!=entry['lfs_sha256']) or (not entry['lfs_sha256'] and blob!=entry['git_blob_id']):
            raise ValueError('Downloaded OPUS file differs from publisher bytes: '+entry['name'])
        verified.append(dict(entry,sha256=sha,git_blob_verified=not bool(entry['lfs_sha256']),
                             lfs_sha256_verified=bool(entry['lfs_sha256'])))
    result={'kind':'public OPUS asset staging','status':'staged_all_files_hash_verified','repository':REPO,
            'revision':REVISION,'revision_kind':'huggingface_git_commit','token':False,
            'execution_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'preparation_source_sha256':digests(__file__)[0],'committed_plan_sha256':digests(plan_file)[0],
            'snapshot_path':str(root),'files':verified,'total_bytes':sum(r['bytes'] for r in verified),
            'card_metadata':plan['card_metadata'],'card_sha256':plan['card_sha256'],'card_url':plan['card_url'],
            'download_and_hash_seconds':time.monotonic()-started,
            'created_at':datetime.now(timezone.utc).isoformat(),'model_loaded':False,'tokenizer_loaded':False,
            'inference_run':False,'quality_metrics':'not_run','environment_changes':False}
    write(output,result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('audit');a.add_argument('output')
    d=sub.add_parser('download');d.add_argument('plan_file');d.add_argument('output')
    args=vars(p.parse_args());action=args.pop('action')
    result=audit(**args) if action=='audit' else download(**args)
    print(json.dumps({k:result[k] for k in ('status','revision','total_bytes','download_and_hash_seconds','card_metadata') if k in result},indent=2))


if __name__=='__main__':main()
