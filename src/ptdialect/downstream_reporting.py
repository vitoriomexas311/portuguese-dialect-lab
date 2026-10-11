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
ENGLISH_COHORT_FIELDS = ('rows', 'contributor_groups', 'benchmark_identity', 'study_identity',
    'native_ordered_id_digest', 'sorted_id_digest', 'split_counts', 'pt_reference_complete',
    'english_reference_complete', 'english_provenance_complete', 'duration_min_seconds', 'duration_max_seconds')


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


def translation_metrics(value, clips):
    if value.get('n') != clips or not value.get('bleu_signature') or not value.get('chrf_signature'):
        raise ValueError('Complete human-reference English metrics and scorer signatures required')
    return {key: finite(value.get(key), key, 100) for key in ('chrf_plus_plus', 'sacrebleu')}


def saved_interval(value, *, difference=False):
    if value is None:
        return None
    if value.get('unit') != 'speaker' or value.get('resamples') != 1000 or value.get('seed') != 42:
        raise ValueError('Only saved1000-speaker bootstrap intervals are supported')
    low, high = value.get('low'), value.get('high')
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in (low, high)) or low > high:
        raise ValueError('Invalid saved percentile interval')
    if not difference and not 0 <= low <= high <= 100:
        raise ValueError('English score interval outside0–100')
    return dict(low=low, high=high, resamples=1000, seed=42, unit='speaker')


def english_label(recipe):
    if recipe.get('dialect_conditioning', {}).get('validated'):
        raise ValueError('Conditioned English requires a separate actual supported runtime schema')
    spec = recipe.get('english', {})
    if spec.get('type') == 'text_mt':
        return spec.get('name', 'text MT')
    if spec.get('type') == 'mlx_text_mt':
        return 'Qwen3 text MT'
    if spec.get('type') == 'direct_speech':
        return 'Whisper ' + str(spec.get('candidate', {}).get('model')) + ' direct ST'
    raise ValueError('Unsupported measured English recipe type')


def english_sections(paths):
    sections, dev_groups = [], {}
    for path in paths:
        report = read_committed_json(path)
        if (report.get('status') != 'completed' or report.get('quality_evaluated') is not True or
                report.get('human_english_provenance_enabled') is not True):
            raise ValueError('Completed actual human-reference English quality is required')
        source = dict(path=str(path), sha256=sha(path))
        cohort = {key: report.get('cohort', {}).get(key) for key in ENGLISH_COHORT_FIELDS}
        split = report.get('split'); clips = 50 if split == 'dev' else 100 if split == 'test' else None
        if (clips is None or cohort.get('rows') != clips or cohort.get('english_reference_complete') != clips or
                cohort.get('english_provenance_complete') != clips or cohort.get('split_counts') != {split: clips} or
                any(not isinstance(cohort.get(key), str) or not cohort[key] for key in
                    ('benchmark_identity', 'study_identity', 'native_ordered_id_digest', 'sorted_id_digest'))):
            raise ValueError('Exact DEV50/test100 human English cohort required')
        if split == 'dev':
            if (report.get('schema') != 'actual-english-dev-v1' or report.get('english_reference_rows') != 50 or
                    report.get('sealed_test_rows_accessed') != 0 or not report.get('runtime_snapshots', {}).get('asr') or
                    not report.get('runtime_snapshots', {}).get('english')):
                raise ValueError('Actual English DEV schema/runtime identity incomplete')
            key = digest(dict(cohort=cohort, asr=report['runtime_snapshots']['asr']))[:16]
            section = dev_groups.setdefault(key, dict(kind='english_dev', group_id=key, cohort=cohort,
                split='dev', candidates=[], paired={}, selected_recipe_id=None,
                interpretation='Human-reference DEV English scores; no model selection is performed by this renderer.'))
            recipe_id = digest(report['recipe'])
            if any(row['recipe_id'] == recipe_id for row in section['candidates']):
                raise ValueError('Duplicate English DEV recipe cannot be silently cherry-picked')
            section['candidates'].append(dict(recipe_id=recipe_id, name=english_label(report['recipe']),
                **translation_metrics(report.get('translation_metrics', {}), clips),
                intervals={}, runtime_snapshot_digest=digest(report['runtime_snapshots']), source_report=source))
        else:
            selection_path = report.get('selection_file')
            if not selection_path:
                raise ValueError('English test requires its committed selection binding')
            selection = bound(dict(path=selection_path, sha256=report.get('selection_sha256')))
            selected = report.get('selected_recipe_id'); expected = [selection.get('selected_recipe_id'), *selection.get('comparison_recipe_ids', [])]
            if (selection.get('kind') != 'sealed-english-selection-v1' or selection.get('frozen') is not True or
                    report.get('no_reselection_or_calibration') is not True or selected != expected[0] or
                    report.get('clips') != 100 or set(report.get('recipes', {})) != set(expected) or
                    set(selection.get('test_recipes', {})) != set(expected)):
                raise ValueError('English test recipes differ from their frozen comparison set')
            candidates = []
            for recipe_id in expected:
                recipe = selection['test_recipes'][recipe_id]
                intervals = {metric: saved_interval(report.get('selected_english_intervals', {}).get(metric))
                             for metric in ('chrf_plus_plus', 'sacrebleu')} if recipe_id == selected else {}
                candidates.append(dict(recipe_id=recipe_id, name=english_label(recipe['recipe']),
                    **translation_metrics(report['recipes'][recipe_id].get('translation_metrics', {}), clips),
                    intervals=intervals, runtime_snapshot_digest=digest(recipe['runtime_snapshots']),
                    source_report=source, is_frozen_selected=recipe_id == selected))
            paired = {}
            for key, value in report.get('paired_comparisons', {}).items():
                if key not in expected[1:] or value.get('resamples') != 1000 or value.get('unit') != 'speaker' or value.get('seed') != 42:
                    raise ValueError('Unexpected English paired comparison or bootstrap unit')
                paired[key] = {}
                for metric in ('chrf_plus_plus', 'sacrebleu'):
                    item = value['metrics'][metric]
                    interval = saved_interval(dict(item, unit='speaker', resamples=1000, seed=42), difference=True)
                    paired[key][metric] = dict(interval, a=finite(item.get('a'), metric, 100),
                        b=finite(item.get('b'), metric, 100), a_minus_b=item.get('a_minus_b'))
                    left = next(row for row in candidates if row['recipe_id'] == selected)[metric]
                    right = next(row for row in candidates if row['recipe_id'] == key)[metric]
                    if (abs(paired[key][metric]['a'] - left) > 1e-12 or abs(paired[key][metric]['b'] - right) > 1e-12 or
                            isinstance(item.get('a_minus_b'), bool) or not isinstance(item.get('a_minus_b'), (int, float)) or
                            not math.isfinite(item['a_minus_b']) or abs(item['a_minus_b'] - left + right) > 1e-12):
                        raise ValueError('Saved English paired scores differ from frozen recipe metrics')
            sections.append(dict(kind='english_test', group_id=digest(dict(cohort=cohort, selection_sha256=report['selection_sha256']))[:16],
                cohort=cohort, split='test', candidates=candidates, paired=paired, selected_recipe_id=selected,
                source_selection=dict(path=selection_path, sha256=report['selection_sha256']),
                interpretation='Frozen selected recipe retained; human-reference all100 scores. Saved intervals condition on this study, not worldwide translation quality.'))
    return [*dev_groups.values(), *sections]


def render_english(section, directory):
    import matplotlib.pyplot as plt
    directory.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
    rows = section['candidates']; names = [row['name'] for row in rows]
    for axis, metric in zip(axes, ('chrf_plus_plus', 'sacrebleu')):
        for index, row in enumerate(rows):
            color = '#26735e' if row.get('is_frozen_selected') else '#366a92'
            axis.bar(index, row[metric], color=color)
            interval = row.get('intervals', {}).get(metric)
            if interval:
                axis.vlines(index, interval['low'], interval['high'], color='black', linewidth=1.5)
        axis.set(xticks=range(len(names)), xticklabels=names, ylim=(0, 100), ylabel=metric + ' (higher is better)')
        axis.tick_params(axis='x', rotation=25)
    fig.suptitle(f"Human-reference English • {section['split'].upper()} • {section['cohort']['rows']} clips\n{section.get('asr_scope', 'Generic upstream ASR or direct ST')}; saved selected-recipe intervals only")
    save_figure(fig, directory / 'english-quality')
    if section['paired']:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
        ids = list(section['paired'])
        names = [next(row['name'] for row in rows if row['recipe_id'] == key) for key in ids]
        for axis, metric in zip(axes, ('chrf_plus_plus', 'sacrebleu')):
            for index, key in enumerate(ids):
                value = section['paired'][key][metric]
                axis.hlines(index, value['low'], value['high'], color='#366a92', linewidth=2)
                axis.plot(value['a_minus_b'], index, 'o', color='#366a92')
            axis.axvline(0, color='black', linewidth=.8)
            axis.set(yticks=range(len(ids)), yticklabels=names,
                     xlabel='Frozen selected minus comparator ' + metric + '\n(positive favors frozen selected)')
        fig.suptitle('Saved paired1000-speaker percentile intervals • same complete human-reference test cohort')
        save_figure(fig, directory / 'english-paired')


def routing_section(path):
    report = read_committed_json(path)
    if report.get('schema') != 'controlled-asr-routing-v1' or report.get('status') != 'completed' or report.get('split') != 'dev':
        raise ValueError('Completed controlled DEV routing schema required; future held-out schemas are unsupported')
    plan = bound(report.get('plan'))
    if (plan.get('schema') != 'asr-conditioning-plan-v1' or not plan.get('sources') or report.get('source_pins') != plan.get('sources') or
            report.get('global_model') != plan.get('global_model') or report.get('routes') != plan.get('routes') or
            set(report.get('conditions', {})) != {'generic', 'predicted', 'oracle', 'wrong'} or
            report.get('quality_only') is not True or report.get('model_switch_latency_measured') is not False):
        raise ValueError('Routing metadata differs from its frozen DEV plan')
    clips = plan['cohort']['clips']; conditions = []
    for name in ('generic', 'predicted', 'oracle', 'wrong'):
        item = report['conditions'][name]; scores = aggregate_asr(item.get('asr_metrics', {}), clips)
        counts = item.get('route_clip_counts', {})
        if (not set(counts) <= set(MODELS) or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in counts.values()) or
                sum(counts.values()) != clips):
            raise ValueError('Routing counts do not retain all clips')
        conditions.append(dict(condition=name, reference_assisted_diagnostic=name in {'oracle', 'wrong'}, **scores))
    supports = [{label: item['speakers'] for label, item in row['per_label'].items()} for row in conditions]
    if any(value != supports[0] for value in supports[1:]):
        raise ValueError('Routing condition label/support cohorts differ')
    return dict(kind='asr_routing_dev', group_id=digest(dict(plan=report['plan'], kind='routing'))[:16],
        cohort={key: plan['cohort'][key] for key in COHORT_FIELDS}, labels=sorted(supports[0]), conditions=conditions,
        source_report=dict(path=str(path), sha256=sha(path)), source_plan={key: report['plan'][key] for key in ('path', 'sha256')},
        interpretation='DEV quality-only replay on reused selection speakers. Oracle/wrong use reference labels and are nondeployable diagnostics; model-switch latency and English conditioning are unmeasured.')


def render_routing(section, directory):
    import matplotlib.pyplot as plt
    import numpy as np
    directory.mkdir(parents=True, exist_ok=True)
    rows, labels = section['conditions'], section['labels']
    names = ['generic', 'predicted dialect', 'oracle reference control', 'wrong-label control']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout='constrained')
    axes[0].bar(names, [row['wer'] for row in rows], color=['#366a92', '#26735e', '#bd8b43', '#b25d61'])
    axes[0].tick_params(axis='x', rotation=25)
    axes[0].set(ylabel='Speaker-then-label macro WER (lower is better)', title='DEV routing replay; reference-assisted controls labeled')
    axes[0].set_ylim(0, max(.05, max(row['wer'] for row in rows) * 1.15))
    matrix = np.array([[row['per_label'][label]['wer'] for label in labels] for row in rows])
    upper = max(float(matrix.max()), 1e-8)
    image = axes[1].imshow(matrix, aspect='auto', cmap='YlOrRd', vmin=0, vmax=upper)
    axes[1].set(xticks=range(len(labels)), xticklabels=labels, yticks=range(4), yticklabels=names, title='Same clips and per-label support')
    plt.setp(axes[1].get_xticklabels(), rotation=35, ha='right')
    for (i, j), value in np.ndenumerate(matrix):
        axes[1].text(j, i, f'{value:.3f}', ha='center', va='center', fontsize=8, color='white' if value > .6 * upper else 'black')
    fig.colorbar(image, ax=axes[1], label='WER may exceed1')
    fig.suptitle(f"{section['cohort']['clips']} DEV clips • quality replay only, no switching latency or English claim")
    save_figure(fig, directory / 'routing-diagnostics')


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
    axes[0].set_ylim(0, max(.05, max(row['wer'] for row in rows) * 1.15))
    matrix = np.array([[row['per_label'][label]['wer'] for label in labels] for row in rows])
    upper = max(float(matrix.max()), 1e-8)
    image = axes[1].imshow(matrix, aspect='auto', cmap='YlOrRd', vmin=0, vmax=upper)
    axes[1].set(xticks=range(len(labels)), xticklabels=labels, yticks=range(len(names)), yticklabels=names,
                title='Per-label speaker-macro WER')
    plt.setp(axes[1].get_xticklabels(), rotation=35, ha='right')
    for (i, j), value in np.ndenumerate(matrix):
        axes[1].text(j, i, f'{value:.3f}', ha='center', va='center', fontsize=8, color='white' if value > .6 * upper else 'black')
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


def generate(asr_plans, output, *, paired=False, resamples=1000, english_reports=(), routing_reports=(),
             selected_asr_reports=(), conditional_english_reports=()):
    import matplotlib
    matplotlib.use('Agg')
    destination = Path(output)
    if destination.exists():
        raise FileExistsError('Choose a fresh downstream report directory; preserve previous evidence')
    sections = [generic_plan(path, paired=paired, resamples=resamples) for path in asr_plans]
    english = english_sections(english_reports)
    routing = [routing_section(path) for path in routing_reports]
    from .downstream_policy_reporting import selected_asr_section, conditional_english_sections, render_selected_asr
    selected_asr = [selected_asr_section(path) for path in selected_asr_reports]
    english.extend(conditional_english_sections(conditional_english_reports))
    if not sections and not english and not routing and not selected_asr:
        raise ValueError('Supply actual committed evidence; no pending scores are rendered')
    if len({section['group_id'] for section in sections}) != len(sections):
        raise ValueError('Duplicate generic cohort plans cannot silently double-count a population')
    destination.mkdir(parents=True)
    source_rows, paired_rows = [], []
    for section in sections:
        directory = destination / section['group_id']
        render_generic(section, directory)
        for row in section['candidates']:
            for label, metric in row['per_label'].items():
                source_rows.append(dict(cohort=section['group_id'], split='dev', model=row['model'], backend=row['backend'],
                    label=label, clips=section['cohort']['clips'], label_speakers=metric['speakers'],
                    overall_wer=row['wer'], per_label_wer=metric['wer'], runtime_snapshot_digest=row['runtime_snapshot_digest'],
                    source_report=row['source_report']['path'], source_report_sha256=row['source_report']['sha256']))
        for model, comparison in section['paired_vs_frozen_global'].items():
            value = comparison['metrics']['speaker_label_macro_wer']
            paired_rows.append(dict(cohort=section['group_id'], split='dev', a=model, b=section['frozen_dev_global'],
                metric='speaker_label_macro_wer', a_value=value['a'], b_value=value['b'], difference=value['a_minus_b'],
                low=value['low'], high=value['high'], resamples=comparison['resamples'], seed=comparison['seed'], unit='speaker',
                source=section['source_plan']['path'], source_sha256=section['source_plan']['sha256']))
    result = dict(schema='aggregate-downstream-report-v1', created_at=utcnow(), code_commit=revision(),
        renderer_source_sha256=sha(__file__), sections=sections,
        english_sections=english, routing_sections=routing, selected_asr_sections=selected_asr,
        model_jobs_executed=False, audio_or_model_artifacts_opened=False,
        private_predictions_opened=bool(paired and sections), new_model_selection=False,
        unprovided_sections=['Selected-policy held-out ASR not supplied; no pending quality numbers invented.'] if not selected_asr else [])
    for section in english:
        render_english(section, destination / ('english-' + section['group_id']))
        for row in section['candidates']:
            source_rows.append(dict(cohort=section['group_id'], split=section['split'], model=row['name'],
                backend='actual conditional ASR + English' if section['kind'].startswith('conditional_') else 'generic English recipe',
                label='human English reference cohort', clips=section['cohort']['rows'], label_speakers=section['cohort'].get('contributor_groups'),
                overall_wer=None, per_label_wer=None, runtime_snapshot_digest=row['runtime_snapshot_digest'],
                source_report=row['source_report']['path'], source_report_sha256=row['source_report']['sha256'],
                chrf_plus_plus=row['chrf_plus_plus'], sacrebleu=row['sacrebleu'],
                chrf_ci_low=(row['intervals'].get('chrf_plus_plus') or {}).get('low'),
                chrf_ci_high=(row['intervals'].get('chrf_plus_plus') or {}).get('high'),
                bleu_ci_low=(row['intervals'].get('sacrebleu') or {}).get('low'),
                bleu_ci_high=(row['intervals'].get('sacrebleu') or {}).get('high')))
        for key, comparison in section['paired'].items():
            for metric, value in comparison.items():
                paired_rows.append(dict(cohort=section['group_id'], split='test', a=section['selected_recipe_id'], b=key,
                    metric=metric, a_value=value['a'], b_value=value['b'], difference=value['a_minus_b'], low=value['low'], high=value['high'],
                    resamples=1000, seed=42, unit='speaker', source=section['source_selection']['path'], source_sha256=section['source_selection']['sha256']))
    for section in routing:
        render_routing(section, destination / ('routing-' + section['group_id']))
        for row in section['conditions']:
            for label, metric in row['per_label'].items():
                source_rows.append(dict(cohort=section['group_id'], split='dev', model=row['condition'], backend='quality-only routing replay',
                    label=label, clips=section['cohort']['clips'], label_speakers=metric['speakers'], overall_wer=row['wer'], per_label_wer=metric['wer'],
                    source_report=section['source_report']['path'], source_report_sha256=section['source_report']['sha256'],
                    reference_assisted_diagnostic=row['reference_assisted_diagnostic']))
    for section in selected_asr:
        render_selected_asr(section, destination / ('selected-asr-' + section['group_id']))
        for name, row in (('global_generic', section['global_generic']), (section['selected_policy'], section['selected'])):
            for label, metric in row['per_label'].items():
                source_rows.append(dict(cohort=section['group_id'], split='test', model=name, backend='actual frozen ASR policy',
                    label=label, clips=section['cohort']['clips'], label_speakers=metric['speakers'], overall_wer=row['wer'], per_label_wer=metric['wer'],
                    runtime_snapshot_digest=section['runtime_snapshot_digest'],source_report=section['source_report']['path'],
                    source_report_sha256=section['source_report']['sha256']))
        value = section['paired_selected_vs_global']
        paired_rows.append(dict(cohort=section['group_id'],split='test',a=section['selected_policy'],b='global_generic',
            metric='speaker_label_macro_wer',a_value=value['a'],b_value=value['b'],difference=value['a_minus_b'],
            low=value['low'],high=value['high'],resamples=1000,seed=42,unit='speaker',
            source=section['source_report']['path'],source_sha256=section['source_report']['sha256']))
    write_json(destination / 'sources.json', result)
    with (destination / 'source-table.csv').open('w', newline='') as stream:
        if source_rows:
            fields = list(dict.fromkeys(key for row in source_rows for key in row))
            writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(source_rows)
    if paired_rows:
        with (destination / 'paired-table.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(paired_rows[0])); writer.writeheader(); writer.writerows(paired_rows)
    lines = ['# Measured downstream evidence', '',
        'Plots contain only completed committed reference-backed measurements on exact separate cohorts. Model choice is retained from its existing DEV freeze, never selected here.', '',
        '[Aggregate CSV](source-table.csv) and [source hashes/provenance](sources.json). Private transcripts and clip/account IDs are not exported.', '']
    if paired_rows:
        lines += ['[Aggregate paired source table](paired-table.csv). No new model or routing policy is selected from these comparisons.', '']
    for section in sections:
        lines += [f"## Generic ASR DEV cohort {section['group_id']}", '',
            f"![Actual five-candidate generic ASR]({section['group_id']}/generic-asr.png)", '', section['interpretation'], '']
        if section['paired_vs_frozen_global']:
            lines += [f"![Matched paired differences]({section['group_id']}/generic-paired.png)", '']
    for section in english:
        lines += [f"## Human-reference English {section['split'].upper()} cohort {section['group_id']}", '',
                  f"![Actual English quality](english-{section['group_id']}/english-quality.png)", '', section['interpretation'], '']
        if section['paired']:
            lines += [f"![Saved paired English differences](english-{section['group_id']}/english-paired.png)", '']
    for section in routing:
        lines += [f"## DEV routing diagnostic {section['group_id']}", '',
                  f"![Routing diagnostic](routing-{section['group_id']}/routing-diagnostics.png)", '', section['interpretation'], '']
    for section in selected_asr:
        lines += [f"## Held-out frozen ASR policy {section['group_id']}", '',
                  f"![Actual frozen ASR policy](selected-asr-{section['group_id']}/selected-policy-asr.png)", '', section['interpretation'], '']
    lines += ['Only supplied actual sections are rendered. No resource probe, failed/partial batch, staged runtime, or unsupported future schema is treated as quality evidence.', '',
        'Read speech, contributor accounts, corpus references, reused DEV selection and unaudited upstream pretraining limit interpretation. Lower WER does not establish dialect detection or English quality.']
    (destination / 'README.md').write_text('\n'.join(lines) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asr-plans', nargs='*', default=[])
    parser.add_argument('--english-reports', nargs='*', default=[])
    parser.add_argument('--routing-reports', nargs='*', default=[])
    parser.add_argument('--selected-asr-reports', nargs='*', default=[])
    parser.add_argument('--conditional-english-reports', nargs='*', default=[])
    parser.add_argument('--output', required=True)
    parser.add_argument('--paired', action='store_true')
    parser.add_argument('--resamples', type=int, default=1000)
    args = vars(parser.parse_args())
    generate(**args)
