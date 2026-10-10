"""Hash two corpus IDs in the public resource pilot; preserve all measured fields."""
import copy
import hashlib
import json
from pathlib import Path
from ptdialect.io import digest,revision,utcnow,write_json


def main():
    path=Path('results/infrastructure/qwen-encoder-probe.json')
    payload=path.read_bytes();original=json.loads(payload)
    identifiers=original.get('selected_training_ids')
    if not isinstance(identifiers,list) or len(identifiers)!=2 or not all(isinstance(x,str) for x in identifiers):
        raise ValueError('Only the observed two-ID publication field may be sanitized')
    private=Path('.artifacts/integration-staging/qwen-encoder-probe-original-private.json')
    if private.exists():raise FileExistsError('Preserve the earlier private original')
    private.parent.mkdir(parents=True,exist_ok=True);private.write_bytes(payload)
    source_sha=hashlib.sha256(payload).hexdigest()
    public=copy.deepcopy(original);public.pop('selected_training_ids')
    public.update(selected_training_id_hashes=[digest(x)[:20] for x in identifiers],selected_training_clip_count=2,
        publication_processing={'original_json_sha256':source_sha,'code_commit':revision(),
            'action':'Only the raw selected-training-ID list is replaced with count and pseudonymous hashes; no measured field changed'})
    unchanged={k:v for k,v in original.items() if k!='selected_training_ids'}
    if any(public[key]!=value for key,value in unchanged.items()):raise ValueError('Measured resource evidence changed')
    write_json(path,public)
    write_json('results/infrastructure/qwen-probe-publication-sanitization.json',dict(
        status='sanitized_current_publication',recorded_at=utcnow(),code_commit=revision(),
        source=str(path),original_json_sha256=source_sha,private_original=str(private),
        fields_replaced=['selected_training_ids'],raw_id_count=2,measured_fields_unchanged=True,
        frozen_backend_source_changed=False,model_or_quality_run=False,
        history='Current published file sanitized. Granular Git history is retained; this is not a history-erasure claim.'))


if __name__=='__main__':main()
