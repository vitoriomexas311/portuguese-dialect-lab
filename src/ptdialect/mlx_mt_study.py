"""Experimental MLX MT on saved machine ASR and the frozen dev-only 50 reference view."""
from __future__ import annotations

import argparse
from pathlib import Path
import uuid

from .asr_study import study_identity
from .benchmark import balanced_subset, benchmark_identity, validate_isolation
from .downstream import score_predictions
from .io import digest, read_committed_json, read_jsonl, revision, utcnow, write_json, write_jsonl
from .mlx_mt import MLXTranslationAdapter
from .mlx_mt_worker import sha


def prepare_inputs(asr_evidence, dev_manifest, plan_file):
    plan = read_committed_json(plan_file)
    if plan.get('kind') != 'development-only-native-translation-pilot':
        raise ValueError('Require the committed dev-only translation pilot plan')
    cohort = plan['cohorts']['covost-dev']
    expected_path = Path(cohort['manifest']).resolve()
    if Path(dev_manifest).resolve() != expected_path:
        raise ValueError('Only the planned custodian dev-only view may be opened; full/sealed manifests are forbidden')
    if sha(expected_path) != cohort['manifest_sha256']:
        raise ValueError('Custodian development-view checksum differs from the committed plan')
    reference = read_jsonl(expected_path)
    validate_isolation(reference)
    if len(reference) != 50 or any(r.get('split') != 'dev' or not r.get('english_provenance') or not r.get('english') for r in reference):
        raise ValueError('Require all 50 verified-human English development references and no sealed rows')
    if benchmark_identity(reference) != cohort['benchmark_identity'] or study_identity(reference) != cohort['study_identity']:
        raise ValueError('Development references differ from the predeclared pilot')
    chosen = balanced_subset([r for r in reference if 3 <= r['duration'] <= 10],50)
    if len(chosen) != 50 or digest([r['id'] for r in chosen]) != cohort['evaluation_digest']:
        raise ValueError('Development sampling differs from the predeclared pilot')
    evidence = read_committed_json(asr_evidence)
    if (evidence.get('status') != 'completed' or evidence.get('split') != 'dev'
            or evidence.get('condition') != 'generic' or evidence.get('task') != 'transcribe'):
        raise ValueError('Require completed committed generic development ASR evidence')
    # Compare public cohort identities before opening any private prediction file.
    if any(evidence.get(k) != cohort[k] for k in ('benchmark_identity','study_identity','evaluation_digest','clips')):
        raise ValueError('Saved ASR is outside the approved dev-only 50 cohort')
    source_path = Path(evidence['private_output']).resolve()/'predictions.jsonl'
    if not source_path.is_relative_to((Path.cwd()/'.artifacts').resolve()):
        raise ValueError('ASR predictions must be trusted local private artifacts')
    source = read_jsonl(source_path)
    index = {r['id']:r for r in source}
    if len(index) != len(source) or set(index) != {r['id'] for r in chosen}:
        raise ValueError('Saved ASR predictions have missing/duplicate/foreign rows')
    ordered = []
    for reference_row in chosen:
        row = index[reference_row['id']]
        expected = {'speaker_id':reference_row['speaker_id'],'label':reference_row['label'],
                    'reference_pt':reference_row['text'],'reference_en':reference_row['english'],
                    'english_provenance':reference_row['english_provenance'],'task':'transcribe'}
        if any(row.get(k) != v for k,v in expected.items()) or not isinstance(row.get('prediction'),str):
            raise ValueError('Saved ASR reference alignment/provenance/string differs from the approved view')
        ordered.append(row)
    return evidence,ordered


def run(asr_evidence, dev_manifest, output, *, plan_file='configs/native-translation-dev.v1.json', adapter_factory=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Use a fresh experimental MT evidence filename')
    evidence,source = prepare_inputs(asr_evidence,dev_manifest,plan_file)
    private = Path('.artifacts/mt-studies')/uuid.uuid4().hex
    private.mkdir(parents=True)
    result = {'status':'running','kind':'experimental-saved-ASR-to-MLX-MT','created_at':utcnow(),
              'code_commit':revision(),'asr_evidence':str(asr_evidence),'asr_evidence_sha256':sha(asr_evidence),
              'asr_run_id':evidence['run_id'],'split':'dev','clips':len(source),
              'evaluation_digest':digest([r['id'] for r in source]),'private_output':str(private),
              'human_english_provenance_enabled':True,'english_reference_rows':50,
              'sealed_test_rows_accessed':0,'worker_input':'machine ASR prediction strings only; no reference/label keys'}
    write_json(output,result)
    adapter = None
    try:
        adapter = (adapter_factory or MLXTranslationAdapter)()
        # Source references/labels remain here for scoring; only strings cross the adapter/worker boundary.
        batch = adapter.translate_batch([r['prediction'] for r in source])
        translations,metadata = batch['translations'],batch['metadata']
        completed = metadata.get('worker',{})
        if (not isinstance(translations,list) or len(translations) != len(source)
                or any(not isinstance(t,str) for t in translations)
                or completed.get('status') != 'completed' or completed.get('expected') != len(source)
                or completed.get('completed') != len(source)):
            raise ValueError('Incomplete worker output cannot produce full-corpus quality metrics')
        rows = [dict(r,translation=t) for r,t in zip(source,translations)]
        write_jsonl(private/'predictions.jsonl',rows)
        scores = score_predictions(rows,english_references_human=True)['translation']
        result.update(status='completed',translation_metrics=scores,candidate_identity=adapter.identity,
                      worker_metadata=metadata,empty_translation_count=sum(not t.strip() for t in translations),
                      reached_token_cap_count=completed.get('reached_token_cap_count'),
                      empty_generated_count=completed.get('empty_generated_count'),
                      empty_source_count=completed.get('empty_source_count'),
                      interpretation='All 50 bounded outputs scored, including empty and token-capped hypotheses; no retry/drop/reference repair')
    except Exception as exc:
        result.update(status='failed',error_type=type(exc).__name__,error=str(exc))
        if adapter is not None and getattr(adapter,'last_metadata',None) is not None:
            result['worker_metadata']=adapter.last_metadata
    finally:
        if adapter is not None:
            try:
                adapter.close()
            except Exception as exc:
                result.update(status='failed',cleanup_error_type=type(exc).__name__,cleanup_error=str(exc))
                result.pop('translation_metrics',None)
        write_json(output,result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('asr_evidence');parser.add_argument('dev_manifest');parser.add_argument('output')
    parser.add_argument('--plan-file',default='configs/native-translation-dev.v1.json')
    args=vars(parser.parse_args());result=run(**args)
    print({k:result[k] for k in ('status','clips','translation_metrics','error') if k in result})
    if result['status']!='completed':raise SystemExit(2)


if __name__=='__main__':main()
