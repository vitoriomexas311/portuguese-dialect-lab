"""Posthoc DEV-only reference/source/DSP audit; no models or benchmark mutation."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import unicodedata
import numpy as np
import jiwer

from .benchmark import balanced_subset
from .downstream import normalize_transcript
from .asr_study import asr_metrics
from .io import digest,read_committed_json,utcnow,revision,write_json

MODELS={'large-v3','medium','small','parakeet','qwen3-asr-0.6b'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def dev_only(path):
    """Skip non-DEV JSONL lines before JSON decoding/reference-field access."""
    rows=[]
    with Path(path).open() as stream:
        for line in stream:
            if not re.search(r'"split"\s*:\s*"dev"',line):continue
            row=json.loads(line)
            if row.get('split')!='dev':raise ValueError('DEV-only line filter disagrees with parsed split')
            rows.append(row)
    return rows


def edit(ref,hyp):
    a=normalize_transcript(ref);b=normalize_transcript(hyp);out=jiwer.process_words(a,b)
    n=out.hits+out.substitutions+out.deletions
    if not n:raise ValueError('Canonical reference must retain words under the frozen normalizer')
    errors=out.substitutions+out.deletions+out.insertions
    return dict(errors=errors,words=n,wer=errors/n)


def word_distance(a,b):
    """Bounded symmetric token edit discrepancy; diagnostic, never a gold reference."""
    left=normalize_transcript(a).split();right=normalize_transcript(b).split();prior=list(range(len(right)+1))
    for i,x in enumerate(left,1):
        current=[i]
        for j,y in enumerate(right,1):current.append(min(current[-1]+1,prior[j]+1,prior[j-1]+(x!=y)))
        prior=current
    return prior[-1]/max(len(left),len(right),1)


def agreement(ref,hypotheses):
    values=list(hypotheses.values());pair=[word_distance(a,b) for a,b in itertools.combinations(values,2)]
    wers=[edit(ref,value)['wer'] for value in values];counts=Counter(normalize_transcript(t) for t in values)
    return dict(mean_pairwise_word_discrepancy=float(np.mean(pair)),maximum_exact_normalized_agreement=max(counts.values()),
        all_five_ref_WER_at_least_half=all(w>=.5 for w in wers),
        high_agreement_reference_disagreement=bool(np.median(pair)<=.2 and all(w>=.5 for w in wers)),
        interpretation='Machine agreement is not independent truth; ambiguity requires Portuguese-proficient human audio/reference review.')


def dsp(samples,samplerate):
    x=np.asarray(samples,dtype=np.float64)
    if x.ndim==2:x=x.mean(axis=1)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all():raise ValueError('Nonempty finite audio required')
    width=max(1,round(.02*samplerate));frames=[x[i:i+width] for i in range(0,len(x),width)]
    return dict(rms=float(np.sqrt(np.mean(x*x))),peak=float(np.max(np.abs(x))),
        near_fullscale_sample_fraction=float(np.mean(np.abs(x)>=.999)),
        near_zero_sample_fraction=float(np.mean(np.abs(x)<.0001)),
        quiet_20ms_frame_fraction=float(np.mean([np.sqrt(np.mean(f*f))<.001 for f in frames])),
        decoded_seconds=len(x)/samplerate,sample_rate=samplerate)


def stats(values):
    values=[float(v) for v in values if v is not None]
    return dict(n=len(values),min=min(values) if values else None,median=float(np.median(values)) if values else None,max=max(values) if values else None,mean=float(np.mean(values)) if values else None)


def source_join(rows,path):
    """Only DEV-matching path fields authorize accessing source text/participant fields."""
    wanted={r['id'].split(':')[-1]+'.mp3':r for r in rows};joined={}
    with Path(path).open(encoding='utf-8') as stream:
        header=next(stream).rstrip('\n').split('\t');idx=header.index('path')
        for line in stream:
            fields=line.rstrip('\n').split('\t')
            if len(fields)<=idx or fields[idx] not in wanted:continue
            item=dict(zip(header,fields));name=item['path']
            if name in joined:raise ValueError('Duplicate matching source path; source join ambiguous')
            row=wanted[name];account=row['speaker_id'].split(':')[-1]
            joined[name]=dict(reference_exact=item.get('sentence')==row['text'],sentence_id_exact=item.get('sentence_id')==row.get('sentence_id'),
                account_exact=item.get('client_id')==account,accent_exact=item.get('accents')==row.get('original_accent'),variant_exact=item.get('variant')==row.get('original_variant'),
                up_votes=int(item['up_votes']) if item.get('up_votes','').isdigit() else None,
                down_votes=int(item['down_votes']) if item.get('down_votes','').isdigit() else None)
    return {row['id']:joined.get(row['id'].split(':')[-1]+'.mp3') for row in rows}


def validate_predictions(rows,predictions):
    index={r['id']:r for r in rows}
    if len(predictions)!=len(rows) or len({r['id'] for r in predictions})!=len(rows) or set(index)!={r['id'] for r in predictions}:raise ValueError('Actual model outputs must cover the exact full DEV cohort')
    for value in predictions:
        row=index[value['id']]
        if (not isinstance(value.get('prediction'),str) or value.get('reference_pt')!=row['text']
                or value.get('speaker_id')!=row['speaker_id'] or value.get('label')!=row['label']
                or value.get('task')!='transcribe' or value.get('prompt') is not None):
            raise ValueError('Prediction/reference/group/prompt provenance mismatch')
    return {v['id']:v['prediction'] for v in predictions}


def aggregate(private):
    labels=sorted({r['label'] for r in private});output={}
    for label in labels:
        rows=[r for r in private if r['label']==label];accounts=sorted({r['account'] for r in rows});by_account=[]
        for ordinal,account in enumerate(accounts,1):
            group=[r for r in rows if r['account']==account];models={}
            for model in sorted(MODELS):
                errors=sum(r['models'][model]['errors'] for r in group);words=sum(r['models'][model]['words'] for r in group)
                models[model]=dict(errors=errors,reference_words=words,wer=errors/words)
            by_account.append(dict(account_ordinal=ordinal,clips=len(group),reference_words=sum(r['reference_words'] for r in group),
                mean_rms=float(np.mean([r['dsp']['rms'] for r in group])),mean_reference_words_per_second=float(np.mean([r['reference_words_per_second'] for r in group])),
                high_agreement_reference_disagreement_clips=sum(r['agreement']['high_agreement_reference_disagreement'] for r in group),models=models))
        source=[r['source'] for r in rows if r['source'] is not None]
        output[label]=dict(clips=len(rows),accounts=len(accounts),header_sample_rate_counts=dict(Counter(str(r['dsp']['sample_rate']) for r in rows)),
            reference_words=stats([r['reference_words'] for r in rows]),reference_words_per_second=stats([r['reference_words_per_second'] for r in rows]),
            duration=stats([r['duration'] for r in rows]),dsp={key:stats([r['dsp'][key] for r in rows]) for key in ('rms','peak','near_fullscale_sample_fraction','near_zero_sample_fraction','quiet_20ms_frame_fraction')},
            source_join=dict(matched=len(source),reference_exact=sum(r['reference_exact'] for r in source),sentence_id_exact=sum(r['sentence_id_exact'] for r in source),account_exact=sum(r['account_exact'] for r in source),accent_exact=sum(r['accent_exact'] for r in source),variant_exact=sum(r['variant_exact'] for r in source),up_votes=stats([r['up_votes'] for r in source]),down_votes=stats([r['down_votes'] for r in source])),
            reference_format_flag_counts={key:sum(r['format_flags'][key] for r in rows) for key in ('replacement_character','nonwhitespace_control','html_like_markup','line_break','has_digit','reference_rate_over_six_words_per_second')},
            machine_discrepancy=stats([r['agreement']['mean_pairwise_word_discrepancy'] for r in rows]),
            high_agreement_reference_disagreement_clips=sum(r['agreement']['high_agreement_reference_disagreement'] for r in rows),
            exact_four_or_more_normalized_hypotheses=sum(r['agreement']['maximum_exact_normalized_agreement']>=4 for r in rows),
            account_summaries=by_account,
            speaker_macro_WER={model:float(np.mean([a['models'][model]['wer'] for a in by_account])) for model in sorted(MODELS)})
    return output


def audit(workspace,plan_file='results/asr-conditioning/fine5-plan.v2.json',output='results/data/regional-reference-audit',*,dev_audit_authorized=False):
    if not dev_audit_authorized:raise ValueError('Explicit DEV-only audit authorization required before private/reference/audio access')
    workspace=Path(workspace).resolve();plan=read_committed_json(plan_file)
    if plan.get('split')!='dev' or set(plan.get('generic_evidence',{}))!=MODELS or plan['cohort']['clips']!=142:raise ValueError('Require exact frozen five-model fine-region DEV plan')
    manifest=workspace/plan['manifest'];manifest_sha=sha(manifest)
    if manifest_sha!=plan['manifest_sha256']:raise ValueError('Frozen manifest bytes changed')
    rows=balanced_subset([r for r in dev_only(manifest) if 3<=r['duration']<=10],50,seed=42)
    if digest([r['id'] for r in rows])!=plan['cohort']['evaluation_digest'] or len(rows)!=142 or len({r['speaker_id'] for r in rows})!=13:raise ValueError('DEV selection/digest/group support changed')
    predictions={};sources={plan_file:sha(plan_file),'frozen_manifest_sha256':manifest_sha};scored={}
    for model,binding in plan['generic_evidence'].items():
        report=read_committed_json(binding['path'])
        if sha(binding['path'])!=binding['sha256'] or report.get('status')!='completed' or report.get('split')!='dev' or report.get('condition')!='generic' or report.get('evaluation_digest')!=plan['cohort']['evaluation_digest']:raise ValueError('Actual frozen generic DEV report changed')
        path=workspace/binding['predictions']
        if sha(path)!=binding['predictions_sha256']:raise ValueError('Actual private prediction bytes changed')
        values=[json.loads(line) for line in path.open() if line.strip()];predictions[model]=validate_predictions(rows,values)
        if asr_metrics(values)!=report['asr_metrics']:raise ValueError('Original official WER metrics do not recompute unchanged')
        sources[binding['path']]=binding['sha256'];sources[model+'_private_predictions_sha256']=binding['predictions_sha256'];scored[model]=report['asr_metrics']
    metadata=workspace/'.artifacts/data/common_voice_17_0/metadata/validated.tsv';sources['historical_validated_metadata_sha256']=sha(metadata);joined=source_join(rows,metadata)
    import soundfile as sf
    private=[];header_mismatches=0;audio_hash_mismatches=0
    for row in rows:
        path=Path(row['path']);info=sf.info(path)
        if sha(path)!=row['audio_sha256']:audio_hash_mismatches+=1
        if abs(info.duration-row['duration'])>.03:header_mismatches+=1
        if not 0<info.duration<=11 or not 1<=info.channels<=8 or not 1<=info.samplerate<=192000:raise ValueError('Unexpected header size outside bounded DSP audit; no silent truncation or partial audit')
        samples,sr=sf.read(path,dtype='float32',always_2d=True);features=dsp(samples,sr);ref=row['text'];hyps={m:predictions[m][row['id']] for m in sorted(MODELS)};n=len(normalize_transcript(ref).split())
        private.append(dict(id=row['id'],account=row['speaker_id'],label=row['label'],reference=ref,hypotheses=hyps,duration=row['duration'],reference_words=n,reference_words_per_second=n/row['duration'],source=joined[row['id']],format_flags=dict(replacement_character='\ufffd' in ref,nonwhitespace_control=any(unicodedata.category(c)=='Cc' and not c.isspace() for c in ref),html_like_markup=bool(re.search(r'<[^>]+>',ref)),line_break='\n' in ref or '\r' in ref,has_digit=any(c.isdigit() for c in ref),reference_rate_over_six_words_per_second=n/row['duration']>6),dsp=features,models={m:edit(ref,t) for m,t in hyps.items()},agreement=agreement(ref,hyps),audio_sha256=row['audio_sha256']))
    if audio_hash_mismatches:raise ValueError('Audio bytes differ; stop rather than audit changed samples')
    aggregate_rows=aggregate(private)
    for label,value in aggregate_rows.items():
        for model in MODELS:
            if not math.isclose(value['speaker_macro_WER'][model],scored[model]['per_label'][label]['speaker_macro_normalized_wer'],rel_tol=0,abs_tol=1e-12):raise ValueError('Per-account diagnostic WER differs from official unchanged metric')
    if sha(manifest)!=manifest_sha or sha(metadata)!=sources['historical_validated_metadata_sha256']:raise ValueError('Audit inputs changed during read-only operation')
    private_dir=workspace/'.artifacts/audits/regional-reference-v1';private_dir.mkdir(parents=True,exist_ok=False);write_json(private_dir/'private-clip-audit.json',private)
    report=dict(schema='posthoc-regional-DEV-reference-audit-v1',created_at=utcnow(),code_commit=revision(),source_sha256=sha(__file__),normalizer_source_sha256=sha(Path(__file__).with_name('downstream.py')),sources=sources,
        cohort=dict(clips=142,account_groups=13,evaluation_digest=plan['cohort']['evaluation_digest'],split='dev'),labels=aggregate_rows,
        header_duration_mismatch_over_30ms=header_mismatches,audio_hash_mismatches=audio_hash_mismatches,
        official_metrics_recomputed_unchanged=True,disposition='unchanged_full_benchmark',references_adjudicated=False,
        scope='Posthoc DEV-only audit of frozen references/source joins/header/DSP and five existing machine outputs; no neural model/new normalizer/cleaning/relabel/refit/selection/test/CoVoST access.',
        limits=['Machine consensus is not gold; ambiguous clips remain unadjudicated.','Two or three account proxies per class confound any accent/content/recording explanation.','Near-fullscale and quiet frames are numerical proxies, not proven clipping or linguistic silence.','All model/reference/audio examples and individual keys stay private.','No published score or policy is changed by this audit.'])
    output=Path(output);output.mkdir(parents=True,exist_ok=True);write_json(output/'source-tables.json',report);markdown(report,output);return report


def markdown(report,output):
    lines=['# Posthoc regional DEV source/reference audit','',report['scope'],'',
        '**Disposition: unchanged full benchmark. No reference has been adjudicated wrong, and no model consensus is used as gold.**','',
        '| Regional self-report | Clips / accounts | Median reference words | Median ref words/s | Median RMS | Median quiet-frame proxy | High-agreement/reference-disagreement flags |','|---|---:|---:|---:|---:|---:|---:|']
    for label,value in report['labels'].items():lines.append(f"| {label} | {value['clips']} / {value['accounts']} | {value['reference_words']['median']:.1f} | {value['reference_words_per_second']['median']:.2f} | {value['dsp']['rms']['median']:.4f} | {value['dsp']['quiet_20ms_frame_fraction']['median']:.3f} | {value['high_agreement_reference_disagreement_clips']} |")
    lines+=['','The machine discrepancy uses the existing frozen normalizer and symmetric word edit distance among the five outputs. The preregistered diagnostic flag requires median pairwise discrepancy≤0.2 and all five reference WER≥0.5. Agreement can reflect correlated model errors, rare words or content mismatch; it cannot prove an incorrect reference or timing boundary. No examples are published.','',
        f"Audio SHA mismatches: {report['audio_hash_mismatches']}. Header duration differences over 30ms: {report['header_duration_mismatch_over_30ms']}. Official stored WER and per-account/per-label diagnostics recompute identically. Source joins/votes, duration/RMS/fullscale/quiet proxies, anonymous account edit totals and complete source hashes are in [aggregate JSON](source-tables.json). Raw references/hypotheses/keys stay ignored and private.",'',
        'Source metadata equality tests a reproducible join, not a recording’s semantic faithfulness. Volunteers’ votes are weak quality metadata, not expert dialect/reference adjudication. DSP proxies do not identify the spoken words. Sparse accounts and content/source confounds prevent attributing an outlier to accent difficulty.','',*report['limits'],'',
        'Any later Portuguese-proficient human review or alternate benchmark would need a separate declared protocol and new version; these results cannot clean/relabel the current data or change frozen validation decisions.','']
    (output/'README.md').write_text('\n'.join(lines))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',required=True);p.add_argument('--plan-file',default='results/asr-conditioning/fine5-plan.v2.json');p.add_argument('--output',default='results/data/regional-reference-audit');p.add_argument('--dev-audit-authorized',action='store_true');a=p.parse_args();r=audit(a.workspace,a.plan_file,a.output,dev_audit_authorized=a.dev_audit_authorized);print(json.dumps({'DEV_clips':r['cohort']['clips'],'disposition':r['disposition']}))
