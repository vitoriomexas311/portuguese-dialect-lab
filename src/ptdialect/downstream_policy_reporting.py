"""Metadata adapters for source-bound policy_evaluation report schemas.

No policy gate is invoked here: gates can verify audio/model files. Only
committed public bindings and saved aggregate measurements are read.
"""
from __future__ import annotations
import math

from .io import digest, read_committed_json
from .downstream_reporting import (ENGLISH_COHORT_FIELDS, aggregate_asr, bound,
    english_label, finite, saved_interval, sha, translation_metrics)


def paired_metric(comparison, name, a, b, clips):
    if (comparison.get('unit') != 'speaker' or comparison.get('resamples') != 1000 or
            comparison.get('seed') != 42 or comparison.get('clips') != clips):
        raise ValueError('Actual fixed1000-speaker paired cohort required')
    value = comparison.get('metrics', {}).get(name, {})
    interval = saved_interval(dict(value, unit='speaker', resamples=1000, seed=42), difference=True)
    if (abs(finite(value.get('a'), name) - a) > 1e-12 or abs(finite(value.get('b'), name) - b) > 1e-12 or
            not isinstance(value.get('a_minus_b'), (int, float)) or isinstance(value['a_minus_b'], bool) or
            not math.isfinite(value['a_minus_b']) or abs(value['a_minus_b'] - a + b) > 1e-12):
        raise ValueError('Saved paired values differ from actual aggregate metrics')
    return dict(interval, a=a, b=b, a_minus_b=value['a_minus_b'])


def policy_metadata(item, snapshot):
    policy = bound(item)
    if (policy.get('schema') != 'portuguese-asr-dev-policy-freeze-v1' or policy.get('frozen') is not True or
            policy.get('split') != 'dev' or snapshot.get('policy_sha256') != item['sha256'] or
            policy.get('selected_policy') != snapshot.get('selected_policy') or
            snapshot.get('selected_policy') not in {'generic', 'predicted_prompt', 'predicted_route'}):
        raise ValueError('Committed actual DEV policy/snapshot binding required')
    return policy


def actual_policy_runtime(actual, snapshot, clips, *, conditional):
    if (actual.get('status') != 'completed' or actual.get('clips') != clips or
            actual.get('policy_sha256') != snapshot.get('policy_sha256') or
            actual.get('selected_policy') != snapshot.get('selected_policy') or
            actual.get('actual_conditional_decoding') is not conditional):
        raise ValueError('Actual complete matching policy execution required; generic evidence cannot substitute')


def prediction_bindings(report, expected):
    files = report.get('private_prediction_files', {})
    if set(files) != set(expected):
        raise ValueError('Exact private prediction file SHA bindings required')
    output = {}
    for key, value in files.items():
        pin = value.get('sha256')
        if (not isinstance(value.get('path'), str) or not value['path'] or not isinstance(pin, str) or
                len(pin) != 64 or any(character not in '0123456789abcdef' for character in pin)):
            raise ValueError('Malformed private prediction file binding')
        output[key] = {name: value[name] for name in ('path', 'sha256')}
    return output


def selected_asr_section(path):
    report = read_committed_json(path)
    if (report.get('schema') != 'actual-selected-asr-test-v1' or report.get('status') != 'completed' or
            report.get('split') != 'test' or report.get('quality_evaluated') is not True or
            report.get('no_reselection_or_calibration') is not True):
        raise ValueError('Actual completed selected-policy held-out ASR schema required')
    plan = bound(report.get('plan'))
    if (plan.get('schema') != 'selected-asr-test-plan-v1' or report.get('source_sha256') != plan.get('source_sha256') or
            report.get('cohort') != plan.get('cohort') or plan.get('recipe', {}).get('paired_bootstrap_resamples') != 1000 or
            plan['recipe'].get('bootstrap_seed') != 42 or plan['recipe'].get('refit_calibration') is not False):
        raise ValueError('Held-out ASR report differs from its pre-test cohort/source/recipe')
    snapshot = plan['policy_snapshot']; policy = policy_metadata(plan['policy'], snapshot)
    clips = plan['cohort']['clips']
    actual_policy_runtime(report.get('selected_runtime', {}), snapshot, clips,
                          conditional=policy['selected_policy'] != 'generic')
    chosen = aggregate_asr(report.get('selected_asr_metrics', {}), clips)
    generic = aggregate_asr(report.get('global_asr_metrics', {}), clips)
    if ({k: v['speakers'] for k, v in chosen['per_label'].items()} !=
            {k: v['speakers'] for k, v in generic['per_label'].items()} or chosen['speakers'] != plan['cohort']['speakers']):
        raise ValueError('Selected/global ASR support populations differ')
    paired = paired_metric(report.get('paired_selected_vs_global', {}), 'speaker_label_macro_wer',
                           chosen['wer'], generic['wer'], clips)
    private = prediction_bindings(report, ('selected', 'global'))
    return dict(kind='selected_asr_test', group_id=digest(dict(plan=report['plan'], kind='heldout-asr'))[:16],
        cohort={k: plan['cohort'][k] for k in ('clips', 'speakers', 'evaluation_digest', 'audio_seconds')},
        benchmark_identity=plan['benchmark_identity'], study_identity=plan['study_identity'],
        selected_policy=policy['selected_policy'], labels=sorted(chosen['per_label']),
        selected=chosen, global_generic=generic, paired_selected_vs_global=paired,
        source_report=dict(path=str(path), sha256=sha(path)), source_plan={k: report['plan'][k] for k in ('path', 'sha256')},
        source_policy={k: plan['policy'][k] for k in ('path', 'sha256')}, runtime_snapshot_digest=digest(snapshot),
        private_prediction_bindings=private,
        interpretation='Actual frozen DEV-selected ASR policy vs global generic on identical held-out speech; generic fallback is allowed per utterance. No test-based model/route/calibration changes.')


def conditional_recipe(item):
    value = bound(item)
    if value.get('schema') != 'conditional-english-recipe-v1' or value.get('policy_snapshot', {}).get('selected_policy') == 'generic':
        raise ValueError('Actual conditional recipe required; generic English is a separate schema')
    policy_metadata(value['asr_policy'], value['policy_snapshot'])
    return value


def conditional_plan(item):
    plan = bound(item)
    if (plan.get('schema') != 'conditional-english-comparison-plan-v1' or len(plan.get('recipes', {})) != 3 or
            set(plan.get('baseline_recipe_ids', [])) != set(plan['recipes'])):
        raise ValueError('Predeclared three-method same-policy English comparison required')
    snapshots, types = set(), set()
    for key, binding in plan['recipes'].items():
        recipe = conditional_recipe(binding)
        if recipe != binding.get('recipe') or digest(recipe['english']) != key:
            raise ValueError('Conditional English recipe binding changed')
        snapshots.add(digest(recipe['policy_snapshot'])); types.add(recipe['english']['type'])
    if len(snapshots) != 1 or types != {'text_mt', 'mlx_text_mt', 'direct_speech'}:
        raise ValueError('English methods do not share the same conditional ASR')
    return plan


def cohort_descriptor(value, split):
    clips = 50 if split == 'dev' else 100
    cohort = {k: value.get(k) for k in ENGLISH_COHORT_FIELDS}
    if (cohort['rows'] != clips or cohort['english_reference_complete'] != clips or
            cohort['english_provenance_complete'] != clips or cohort['split_counts'] != {split: clips} or
            not all(cohort.get(k) for k in ('benchmark_identity', 'study_identity', 'native_ordered_id_digest', 'sorted_id_digest'))):
        raise ValueError('Complete exact conditional English DEV50/test100 cohort required')
    return cohort


def conditional_english_sections(paths):
    dev, sections = {}, []
    for path in paths:
        report = read_committed_json(path)
        if report.get('status') != 'completed' or report.get('quality_evaluated') is not True:
            raise ValueError('Actual completed conditional English quality required')
        source = dict(path=str(path), sha256=sha(path)); schema = report.get('schema')
        if schema == 'actual-conditional-english-dev-v1':
            if report.get('split') != 'dev' or report.get('human_english_provenance_enabled') is not True or report.get('english_reference_rows') != 50 or report.get('sealed_test_rows_accessed') != 0:
                raise ValueError('Actual conditional human-reference DEV50 required')
            plan = conditional_plan(report.get('comparison')); key = report.get('recipe_id')
            if (key not in plan['recipes'] or report.get('recipe') != plan['recipes'][key]['recipe'] or
                    report.get('source_sha256') != plan.get('source_sha256') or report.get('metric_versions') != plan.get('metric_versions') or
                    report.get('cohort') != plan['custody']['aggregate']['dev50_view']):
                raise ValueError('Conditional DEV report changed its bound recipe/source/cohort')
            cohort = cohort_descriptor(report['cohort'], 'dev'); recipe = report['recipe']
            actual_policy_runtime(report.get('actual_asr_policy_runtime', {}), recipe['policy_snapshot'], 50, conditional=True)
            private = prediction_bindings(report, ('dev',))
            group = digest(dict(comparison=report['comparison'], cohort=cohort))[:16]
            section = dev.setdefault(group, dict(kind='conditional_english_dev', asr_scope='Actual conditional ASR policy; generic fallback allowed',
                group_id=group, cohort=cohort, split='dev', candidates=[], paired={}, selected_recipe_id=None,
                interpretation='Actual same conditional ASR policy executes on all DEV50 speech before English, including generic fallback for abstained/unsupported decisions; this does not prove every utterance was prompted/rerouted. English scores reuse DEV selection data. No selection is performed here.'))
            if any(row['recipe_id'] == key for row in section['candidates']):
                raise ValueError('Duplicate conditional English DEV recipe')
            section['candidates'].append(dict(recipe_id=key, name=english_label(dict(english=recipe['english'])),
                **translation_metrics(report.get('translation_metrics', {}), 50), intervals={},
                runtime_snapshot_digest=digest(dict(policy=recipe['policy_snapshot'], english=recipe['english_snapshot'])),
                private_prediction_bindings=private, source_report=source))
        elif schema == 'actual-conditional-english-test-v1':
            if report.get('split') != 'test' or report.get('no_reselection_or_calibration') is not True or report.get('clips') != 100:
                raise ValueError('Fixed all100 conditional English test required')
            choice = bound(report.get('selection')); plan = conditional_plan(choice.get('comparison'))
            expected = choice.get('test_recipe_ids', []); selected = choice.get('selected_recipe_id')
            if (choice.get('schema') != 'conditional-english-selection-v1' or choice.get('frozen') is not True or
                    choice.get('source_sha256') != plan.get('source_sha256') or choice.get('metric_versions') != plan.get('metric_versions') or
                    selected != report.get('selected_recipe_id') or set(expected) != set(plan['recipes']) or
                    set(report.get('results', {})) != set(expected) or selected not in expected or
                    choice.get('custody') != plan.get('custody')):
                raise ValueError('Conditional test changed frozen selection/comparators/custody')
            if (report.get('source_sha256') != plan.get('source_sha256') or report.get('metric_versions') != plan.get('metric_versions')):
                raise ValueError('Conditional test source/scorer metadata changed')
            expected_cohort = choice['custody']['aggregate']['test100_balanced_subset_limit10000_seed42']
            observed_cohort = report.get('cohort')
            descriptor_fields = set(ENGLISH_COHORT_FIELDS)
            frozen_lineage_fields = {'ordered_id_digest', 'selection'}
            if (not isinstance(observed_cohort, dict) or set(observed_cohort) != descriptor_fields or
                    not descriptor_fields <= set(expected_cohort) or
                    set(expected_cohort) - descriptor_fields - frozen_lineage_fields or
                    any(observed_cohort[key] != expected_cohort[key] for key in descriptor_fields)):
                raise ValueError('Observed conditional English test cohort differs')
            if (report.get('human_english_provenance_enabled') is not True or report.get('english_reference_rows') != 100 or
                    report.get('sealed_test_rows_accessed') != 100):
                raise ValueError('Conditional English human provenance disabled')
            cohort = cohort_descriptor(expected_cohort, 'test')
            private = prediction_bindings(report, expected)
            recipe = plan['recipes'][selected]['recipe']
            actual_policy_runtime(report.get('actual_asr_policy_runtime', {}), recipe['policy_snapshot'], 100, conditional=True)
            candidates = []
            for key in expected:
                candidate = plan['recipes'][key]['recipe']
                intervals = {metric: saved_interval(report.get('selected_confidence_intervals', {}).get(metric))
                             for metric in ('chrf_plus_plus', 'sacrebleu')} if key == selected else {}
                candidates.append(dict(recipe_id=key, name=english_label(dict(english=candidate['english'])),
                    **translation_metrics(report['results'][key].get('translation_metrics', {}), 100), intervals=intervals,
                    runtime_snapshot_digest=digest(dict(policy=candidate['policy_snapshot'], english=candidate['english_snapshot'])),
                    source_report=source, is_frozen_selected=key == selected))
            paired = {}
            for key, comparison in report.get('paired_comparisons', {}).items():
                if key not in expected or key == selected:
                    raise ValueError('Unexpected conditional English comparator')
                paired[key] = {metric: paired_metric(comparison, metric,
                    next(row[metric] for row in candidates if row['recipe_id'] == selected),
                    next(row[metric] for row in candidates if row['recipe_id'] == key), 100)
                    for metric in ('chrf_plus_plus', 'sacrebleu')}
            sections.append(dict(kind='conditional_english_test', asr_scope='Actual conditional ASR policy; generic fallback allowed',
                group_id=digest(dict(selection=report['selection'], cohort=cohort))[:16], cohort=cohort, split='test',
                candidates=candidates, paired=paired, selected_recipe_id=selected,
                cohort_provenance='Observed report exactly matches frozen custody', private_prediction_bindings=private,
                source_selection={k: report['selection'][k] for k in ('path', 'sha256')},
                interpretation='Frozen conditional-ASR/English policy executes on all100 human-reference utterances with allowed generic fallback. The policy execution flag does not prove every utterance received a prompt/alternate route; generic-policy English evidence cannot substitute.'))
        else:
            raise ValueError('Unsupported conditional English schema')
    return [*dev.values(), *sections]


def render_selected_asr(section, directory):
    import matplotlib.pyplot as plt
    import numpy as np
    from .downstream_reporting import save_figure
    directory.mkdir(parents=True, exist_ok=True)
    rows = [section['global_generic'], section['selected']]; names = ['global generic', 'frozen ' + section['selected_policy']]
    labels = section['labels']; fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), layout='constrained')
    axes[0].bar(names, [row['wer'] for row in rows], color=['#366a92', '#26735e']); axes[0].tick_params(axis='x', rotation=25)
    axes[0].set(ylabel='Speaker-then-label macro WER (lower is better)', title='Actual held-out ASR; frozen policy retained')
    axes[0].set_ylim(0, max(.05, max(row['wer'] for row in rows) * 1.15))
    matrix = np.array([[row['per_label'][label]['wer'] for label in labels] for row in rows])
    upper = max(float(matrix.max()), 1e-8)
    image = axes[1].imshow(matrix, aspect='auto', cmap='YlOrRd', vmin=0, vmax=upper)
    axes[1].set(xticks=range(len(labels)), xticklabels=labels, yticks=range(2), yticklabels=names, title='Per-label speaker-macro WER')
    plt.setp(axes[1].get_xticklabels(), rotation=35, ha='right'); fig.colorbar(image, ax=axes[1])
    for (i, j), value in np.ndenumerate(matrix):
        axes[1].text(j, i, f'{value:.3f}', ha='center', va='center', color='white' if value > .6 * upper else 'black')
    value = section['paired_selected_vs_global']; axes[2].hlines(0, value['low'], value['high']); axes[2].plot(value['a_minus_b'], 0, 'o')
    axes[2].axvline(0, color='black', linewidth=.8); axes[2].set(yticks=[], xlabel='Selected minus generic WER\n(negative favors selected)', title='Saved paired1000-speaker percentile interval')
    fig.suptitle(f"Held-out Portuguese ASR • {section['cohort']['clips']} clips/{section['cohort']['speakers']} accounts • no test reselection")
    save_figure(fig, directory / 'selected-policy-asr')
