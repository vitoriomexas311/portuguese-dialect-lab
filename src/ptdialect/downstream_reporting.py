"""Aggregate-only downstream figures from committed, cohort-bound measurements.

No model execution, recipe selection, source manifests or audio reads. Private
prediction text is opened only for an explicitly requested hash-bound paired
bootstrap using the existing downstream_comparison implementation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from .io import digest, read_committed_json, read_jsonl, revision, utcnow, write_json

MODELS = ('large-v3', 'medium', 'parakeet', 'qwen3-asr-0.6b', 'small')
WER = 'speaker_then_label_macro_normalized_wer'
COHORT_FIELDS = ('benchmark_identity', 'study_identity', 'evaluation_digest', 'clips')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bound(item):
    if not isinstance(item, dict) or not isinstance(item.get('path'), str):
        raise ValueError('A committed public report path and SHA256 are required')
    value = read_committed_json(item['path'])
    if sha(item['path']) != item.get('sha256'):
        raise ValueError('Committed downstream report hash changed')
    return value


def finite(value, name, maximum=None):
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or
            not math.isfinite(value) or value < 0 or maximum is not None and value > maximum):
        raise ValueError('Invalid measured ' + name)
    return float(value)


def aggregate_asr(metrics, clips):
    if metrics.get('status') != 'measured' or metrics.get('clips') != clips:
        raise ValueError('Complete reference-backed Portuguese quality is required')
    per_label = metrics.get('per_label')
    if not isinstance(per_label, dict) or not per_label:
        raise ValueError('ASR per-label reference metrics are missing')
    labels = {}
    for label, values in per_label.items():
        count = values.get('speakers')
        if not isinstance(label, str) or not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise ValueError('ASR label/support metadata invalid')
        labels[label] = dict(wer=finite(values.get('speaker_macro_normalized_wer'), 'per-label WER'), speakers=count)
    if sum(value['speakers'] for value in labels.values()) != metrics.get('speakers'):
        raise ValueError('ASR per-label account support differs from total support')
    # WER can legitimately exceed one because insertions are counted.
    overall = finite(metrics.get(WER), 'WER')
    if abs(overall - sum(value['wer'] for value in labels.values()) / len(labels)) > 1e-12:
        raise ValueError('Overall ASR WER differs from its declared label-macro objective')
    return dict(wer=overall, speakers=metrics['speakers'], per_label=labels)


def runtime_matches(report, declared, model):
    snapshot = declared.get('snapshot', {})
    if declared.get('candidate', {}).get('model') != model:
        raise ValueError('Declared runtime candidate model differs from report')
    if model == 'qwen3-asr-0.6b':
        runs = report.get('native_runs', [])
        if (snapshot.get('identity') != report.get('runtime_identity') or not snapshot.get('identity') or
                len(runs) != 1 or runs[0].get('identity') != snapshot['identity'] or
                runs[0].get('status') != 'completed' or runs[0].get('worker_guard', {}).get('exit_code') != 0 or
                runs[0].get('worker_guard', {}).get('reason') is not None):
            raise ValueError('Qwen report/runtime identity or completion mismatch')
        counts = report.get('progress_counts', {})
        if counts.get('requested_clips') != report['clips'] or counts.get('completed_clips') != report['clips']:
            raise ValueError('Incomplete Qwen ASR cohort')
    else:
        runs = report.get('native', [])
        if len(runs) != 1 or any(r.get('status') != 'completed' or r.get('process_exit_code') != 0 or
                                 r.get('metal_acceleration_claim') is not True for r in runs):
            raise ValueError('Completed native runtime proof required')
        actual = runs[0]
        model_identity = {k: v for k, v in actual.get('model', {}).items() if k != 'path'}
        runtime = {k: v for k, v in actual.get('runtime', {}).items() if k not in {'binary', 'gpu_runtime_status'}}
        if (not model_identity or not runtime or runtime.get('source_tracked_changes') or
                model_identity != snapshot.get('model') or runtime != snapshot.get('runtime')):
            raise ValueError('Native report differs from the committed model/runtime snapshot')
    return digest(snapshot)


def generic_plan(path, *, paired=False, resamples=1000):
    plan = read_committed_json(path)
    if plan.get('schema') != 'asr-conditioning-plan-v1' or plan.get('split') != 'dev':
        raise ValueError('Committed completed five-candidate DEV conditioning plan required')
    evidence = plan.get('generic_evidence', {})
    if set(evidence) != set(MODELS) or set(plan.get('runtime', {})) != set(MODELS) or plan.get('global_model') not in MODELS:
        raise ValueError('All five generic candidates and frozen global choice required')
    cohort = {key: plan['cohort'][key] for key in COHORT_FIELDS}
    output, private, labels, support = [], {}, None, None
    for model in MODELS:
        binding = evidence[model]; report = bound(binding)
        backend = 'mlx-qwen3-asr/metal' if model == 'qwen3-asr-0.6b' else 'nemo/metal' if model == 'parakeet' else 'whisper.cpp/metal'
        if (report.get('status') != 'completed' or report.get('split') != 'dev' or report.get('model') != model or
                report.get('backend') != backend or report.get('condition') != 'generic' or report.get('task') != 'transcribe' or
                report.get('translator') is not None or report.get('maximum_per_label') != 50 or
                report.get('clip_duration_range_seconds') != [3, 10] or
                any(report.get(k) != v for k, v in cohort.items()) or
                backend == 'whisper.cpp/metal' and report.get('beam_size') != 5):
            raise ValueError('Generic ASR report cohort/recipe/status mismatch')
        scores = aggregate_asr(report.get('asr_metrics', {}), cohort['clips'])
        current_labels = tuple(sorted(scores['per_label']))
        if labels is not None and labels != current_labels:
            raise ValueError('Generic ASR label populations differ')
        labels = current_labels
        current_support = {label: value['speakers'] for label, value in scores['per_label'].items()}
        if support is not None and support != current_support:
            raise ValueError('Generic ASR per-label account support differs')
        support = current_support
        output.append(dict(model=model, backend=backend, split='dev', condition='generic', **scores,
            runtime_snapshot_digest=runtime_matches(report, plan['runtime'][model], model),
            source_report=dict(path=binding['path'], sha256=binding['sha256']),
            is_frozen_dev_global=model == plan['global_model']))
        if paired:
            prediction_path = Path(binding['predictions'])
            if sha(prediction_path) != binding.get('predictions_sha256'):
                raise ValueError('Private generic prediction bytes changed')
            rows = read_jsonl(prediction_path)
            if (len(rows) != cohort['clips'] or len({r['id'] for r in rows}) != len(rows) or
                    digest([r['id'] for r in rows]) != cohort['evaluation_digest'] or
                    any(r.get('task') != 'transcribe' or r.get('prompt') is not None or
                        not isinstance(r.get('prediction'), str) or not isinstance(r.get('reference_pt'), str) for r in rows)):
                raise ValueError('Private generic prediction cohort or provenance mismatch')
            # ASR diagnostics must not create a new English metric from an
            # incidental translation field in a private row.
            private[model] = [{key: value for key, value in row.items() if key != 'translation'} for row in rows]
    comparisons = {}
    if paired:
        from .downstream_comparison import compare
        baseline = plan['global_model']
        for model in MODELS:
            if model == baseline:
                continue
            comparison = compare(private[model], private[baseline], resamples=resamples, seed=42)
            metric = comparison['metrics'].get('speaker_label_macro_wer')
            observed = {row['model']: row['wer'] for row in output}
            if metric is None or abs(metric['a'] - observed[model]) > 1e-12 or abs(metric['b'] - observed[baseline]) > 1e-12:
                raise ValueError('Paired metric scorer differs from the saved measured WER')
            comparisons[model] = comparison
    return dict(kind='generic_asr_dev', cohort=cohort, labels=list(labels),
        group_id=digest(cohort)[:16], frozen_dev_global=plan['global_model'], candidates=output,
        paired_vs_frozen_global=comparisons,
        source_plan=dict(path=str(path), sha256=sha(path)),
        private_prediction_bindings=[dict(model=model, path=item['predictions'], sha256=item['predictions_sha256'])
                                     for model, item in evidence.items()] if paired else [],
        interpretation='DEV-selected global retained; paired intervals reuse selection speakers, are descriptive, and do not correct adaptive selection bias.')


def save_figure(fig, path):
    import matplotlib.pyplot as plt
    for extension in ('png', 'svg'):
        fig.savefig(path.with_suffix('.' + extension), dpi=170, bbox_inches='tight')
    plt.close(fig)


def render_generic(section, directory):
    import matplotlib.pyplot as plt
    import numpy as np
    directory.mkdir(parents=True, exist_ok=True)
    rows, labels = section['candidates'], section['labels']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout='constrained')
    names = [r['model'] for r in rows]
    axes[0].bar(names, [r['wer'] for r in rows], color=['#26735e' if r['is_frozen_dev_global'] else '#366a92' for r in rows])
    axes[0].tick_params(axis='x', rotation=30)
    axes[0].set(ylabel='Speaker-then-label macro normalized WER (lower is better)', title='All five actual generic DEV candidates')
    matrix = np.array([[row['per_label'][label]['wer'] for label in labels] for row in rows])
    image = axes[1].imshow(matrix, aspect='auto', cmap='YlOrRd', vmin=0)
    axes[1].set(xticks=range(len(labels)), xticklabels=labels, yticks=range(len(names)), yticklabels=names,
                title='Per-label speaker-macro WER')
    plt.setp(axes[1].get_xticklabels(), rotation=35, ha='right')
    for (i, j), value in np.ndenumerate(matrix):
        axes[1].text(j, i, f'{value:.3f}', ha='center', va='center', fontsize=8)
    fig.colorbar(image, ax=axes[1], label='WER; values may exceed 1')
    fig.suptitle(f"Generic Portuguese ASR • {len(labels)} supplied labels • {section['cohort']['clips']} DEV clips\nFixed cohort {section['group_id']}; green marks the existing DEV choice, no new selection")
    save_figure(fig, directory / 'generic-asr')
    comparisons = section['paired_vs_frozen_global']
    if comparisons:
        fig, axis = plt.subplots(figsize=(8, 4.5), layout='constrained')
        for index, (model, result) in enumerate(comparisons.items()):
            value = result['metrics']['speaker_label_macro_wer']
            axis.hlines(index, value['low'], value['high'], color='#366a92', linewidth=2)
            axis.plot(value['a_minus_b'], index, 'o', color='#366a92')
        axis.axvline(0, color='black', linewidth=.8)
        axis.set(yticks=range(len(comparisons)), yticklabels=list(comparisons),
            xlabel='Candidate minus frozen global WER (negative favors candidate)',
            title='Paired speaker-stratified percentile intervals\nSame DEV used for selection; no superiority/significance claim')
        save_figure(fig, directory / 'generic-paired')


def generate(asr_plans, output, *, paired=False, resamples=1000):
    import matplotlib
    matplotlib.use('Agg')
    destination = Path(output)
    if destination.exists():
        raise FileExistsError('Choose a fresh downstream report directory; preserve previous evidence')
    sections = [generic_plan(path, paired=paired, resamples=resamples) for path in asr_plans]
    if len({section['group_id'] for section in sections}) != len(sections):
        raise ValueError('Duplicate generic cohort plans cannot silently double-count a population')
    destination.mkdir(parents=True)
    source_rows = []
    for section in sections:
        directory = destination / section['group_id']
        render_generic(section, directory)
        for row in section['candidates']:
            for label, metric in row['per_label'].items():
                source_rows.append(dict(cohort=section['group_id'], split='dev', model=row['model'], backend=row['backend'],
                    label=label, clips=section['cohort']['clips'], label_speakers=metric['speakers'],
                    overall_wer=row['wer'], per_label_wer=metric['wer'], runtime_snapshot_digest=row['runtime_snapshot_digest'],
                    source_report=row['source_report']['path'], source_report_sha256=row['source_report']['sha256']))
    result = dict(schema='aggregate-downstream-report-v1', created_at=utcnow(), code_commit=revision(),
        renderer_source_sha256=sha(__file__), sections=sections,
        model_jobs_executed=False, audio_or_model_artifacts_opened=False,
        private_predictions_opened=paired, new_model_selection=False,
        unprovided_sections=['Selected-policy held-out ASR and English are not supplied; no pending quality numbers or narrative invented.'])
    write_json(destination / 'sources.json', result)
    with (destination / 'source-table.csv').open('w', newline='') as stream:
        if source_rows:
            writer = csv.DictWriter(stream, fieldnames=list(source_rows[0])); writer.writeheader(); writer.writerows(source_rows)
    lines = ['# Measured downstream evidence', '',
        'Plots contain only completed committed reference-backed measurements on exact separate cohorts. Model choice is retained from its existing DEV freeze, never selected here.', '',
        '[Aggregate CSV](source-table.csv) and [source hashes/provenance](sources.json). Private transcripts and clip/account IDs are not exported.', '']
    for section in sections:
        lines += [f"## Generic ASR DEV cohort {section['group_id']}", '',
            f"![Actual five-candidate generic ASR]({section['group_id']}/generic-asr.png)", '', section['interpretation'], '']
        if section['paired_vs_frozen_global']:
            lines += [f"![Matched paired differences]({section['group_id']}/generic-paired.png)", '']
    lines += ['Only supplied actual sections are rendered. No resource probe, failed/partial batch, staged runtime, or unsupported future schema is treated as quality evidence.', '',
        'Read speech, contributor accounts, corpus references, reused DEV selection and unaudited upstream pretraining limit interpretation. Lower WER does not establish dialect detection or English quality.']
    (destination / 'README.md').write_text('\n'.join(lines) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asr-plans', nargs='+', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--paired', action='store_true')
    parser.add_argument('--resamples', type=int, default=1000)
    args = vars(parser.parse_args())
    generate(**args)
