"""Preserve the observed completed record before excluding contaminated provenance."""
import hashlib
import json
from pathlib import Path
from ptdialect.io import revision, utcnow, write_json


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    source=Path('results/experiments/D11/D11-dev-s42-20261201T204018955509+0000.json')
    row=json.loads(source.read_text())
    if (row.get('status')!='completed' or row.get('evaluation_split')!='dev'
            or row.get('feature_model_overrides')!={'whisper':'openai/whisper-medium'}
            or len(row.get('feature_identities',[]))!=4):
        raise ValueError('Only the exact observed four-identity medium development incident is supported')
    own=[i for i in row['feature_identities'] if i.get('model_id')=='openai/whisper-medium']
    foreign=[i for i in row['feature_identities'] if i not in own]
    if len(own)!=1 or {i.get('feature') for i in foreign}!={'xlsr','wavlm','whisper'}:
        raise ValueError('Observed metadata differs from the documented incident; investigate instead')
    directory=Path('results/infrastructure/feature-provenance-incident-001')
    directory.mkdir(parents=True,exist_ok=True)
    original=directory/'original-completed-result.json'
    if original.exists():raise FileExistsError('Never overwrite incident evidence')
    original.write_bytes(source.read_bytes())
    audit=dict(status='quarantined_pending_cached_replay',recorded_at=utcnow(),code_commit=revision(),
        source_result=str(source),original_result=str(original),original_result_sha256=sha(original),
        original_artifact_sha256=sha(row['model_artifact']),model_artifact_mutated=False,
        own_identity=own[0],foreign_identities=foreign,
        cause='Runner read every shared global feature event after its start offset; a concurrent cache-only D36 run appended unrelated component events.',
        measured_macro_f1=row['metrics']['speaker_balanced_macro_f1'],
        interpretation='Numerical medium feature extraction/head evaluation occurred, but provenance is ineligible for selection until an isolated cached replay. No score or weight is repaired.',
        remedy='Per-process owned feature-event capture without changing frozen extractor/cache identities; rerun the same C1 classifier from existing medium vectors.')
    write_json(directory/'audit.json',audit)
    row.update(status='invalid_provenance',original_status='completed',selection_eligible=False,
        provenance_incident=str(directory/'audit.json'),
        error='Unrelated shared-log identities contaminated provenance; original completed record preserved, isolated cached replay required')
    write_json(source,row)


if __name__=='__main__':main()
