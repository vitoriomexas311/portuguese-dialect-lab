"""Standalone public-only external report; fixed finalist order, no reselection."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import itertools
import json
import math
from pathlib import Path
import re

import numpy as np

from .io import digest, read_committed_json, revision, utcnow, write_json
from .full_label_study import sha
from .metrics import detection_metrics, deployed_detection_metrics, speaker_weights

METHODS = ('D38', 'D34', 'D11')
LABELS = ['pt-BR', 'pt-PT']
PAIRS = tuple(itertools.combinations(METHODS, 2))
COUNTS = {'pt-BR': {'clips': 814, 'accounts': 90}, 'pt-PT': {'clips': 16, 'accounts': 2}}
PROTOCOL = 'docs/methods/external-reporting.md'


def binding(path): return dict(path=str(path), sha256=sha(path))


def bound(item):
    value = read_committed_json(item['path'])
    if sha(item['path']) != item['sha256']: raise ValueError('Committed external evidence hash differs')
    return value


def number(value, *, lower=0., upper=1.):
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or
            not lower <= value <= upper): raise ValueError('Invalid saved external metric')
    return float(value)


def same(a, b):
    if a is None or b is None:
        if a is not b: raise ValueError('Undefined external selective accuracy differs')
    elif not math.isclose(float(a), float(b), abs_tol=1e-9, rel_tol=1e-9):
        raise ValueError('External metrics differ from matched public prediction/confusion support')


def interval(value, *, deployed, threshold):
    if value is None: return None
    if (value.get('resamples') != 1000 or value.get('unit') != 'speaker' or
            value.get('stratified_by_reference_label') is not True or
            value.get('metric') != ('deployed_all_reference_macro_f1' if deployed else 'closed_set_macro_f1') or
            (deployed and value.get('fixed_threshold') != threshold)):
        raise ValueError('Saved external interval unit/policy differs')
    low, high = number(value.get('low')), number(value.get('high'))
    if low > high: raise ValueError('Invalid saved external interval ordering')
    return dict(low=low, high=high, resamples=1000, unit='source account', fixed_threshold=threshold if deployed else None)


def validate_metrics(value, *, deployed, threshold):
    if value.get('clips') != 830 or value.get('speakers') != 92:
        raise ValueError('Whole830/92 metric support required')
    scores = {key: number(value.get(key)) for key in ('speaker_balanced_macro_f1', 'balanced_accuracy', 'accuracy')}
    recall = value.get('per_class_recall', {})
    if set(recall) != set(LABELS): raise ValueError('External reference label order/support differs')
    scores['per_class_recall'] = {label: number(recall[label]) for label in LABELS}
    name = 'confusion_matrix_with_abstention' if deployed else 'confusion_matrix'
    matrix = np.asarray(value.get(name), dtype=float)
    if matrix.shape != (2, 3 if deployed else 2) or not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError('External confusion shape/weights invalid')
    np.testing.assert_allclose(matrix.sum(axis=1), [90, 2], atol=1e-8, rtol=0,
                               err_msg='External confusion must retain90BR/twoPT account weights')
    tp = np.diag(matrix[:, :2]); fn = matrix.sum(axis=1) - tp; fp = matrix[:, :2].sum(axis=0) - tp
    f1 = np.divide(2*tp, 2*tp+fp+fn, out=np.zeros(2), where=2*tp+fp+fn > 0)
    same(scores['speaker_balanced_macro_f1'], f1.mean()); same(scores['accuracy'], tp.sum()/92)
    same(scores['balanced_accuracy'], np.mean(tp/[90, 2]))
    for index, label in enumerate(LABELS): same(scores['per_class_recall'][label], tp[index]/[90, 2][index])
    scores['confusion_matrix'] = matrix.tolist()
    if deployed:
        if (value.get('threshold') != threshold or value.get('confusion_reference_labels') != LABELS or
                value.get('confusion_prediction_labels') != [*LABELS, '__abstain__']):
            raise ValueError('External stored deployment policy/abstention column differs')
        scores['coverage'] = number(value.get('coverage'))
        for key, limit in (('accepted_clips',830),('abstained_clips',830),('accepted_speakers',92)):
            count=value.get(key)
            if isinstance(count,bool) or not isinstance(count,int) or not 0<=count<=limit:
                raise ValueError('Invalid external accepted-account/clip support')
            scores[key]=count
        accepted = matrix[:, :2].sum(); same(scores['coverage'], accepted/92)
        observed = value.get('accepted_only_accuracy')
        if accepted == 0:
            if observed is not None or value.get('accepted_clips') != 0 or value.get('abstained_clips') != 830:
                raise ValueError('Reject-all must have null accepted accuracy, zero coverage and830 abstentions')
            scores['accepted_only_accuracy'] = None
        else:
            scores['accepted_only_accuracy'] = number(observed); same(observed, tp.sum()/accepted)
        if scores['accepted_clips'] + scores['abstained_clips'] != 830 or scores['accepted_speakers'] > scores['accepted_clips']:
            raise ValueError('External accepted/abstained clip counts differ')
    return scores


def ordinal_predictions(rows, *, contrast):
    if rows is None: return None
    if not isinstance(rows, list) or len(rows) != 830: raise ValueError('All830 public ordinal prediction rows required')
    indexed = {}
    for value in rows:
        index = value.get('row'); account = value.get('account'); label = value.get('reference')
        if (isinstance(index, bool) or not isinstance(index, int) or index not in range(830) or index in indexed or
                not isinstance(account, str) or not re.fullmatch(r'account-\d{3}', account) or label not in LABELS):
            raise ValueError('Malformed/duplicate external ordinal row/account/reference')
        if contrast and set(value.get('methods', {})) != set(METHODS): raise ValueError('All three primary predictions required per row')
        indexed[index] = value
    ordered = [indexed[i] for i in range(830)]; groups = defaultdict(set)
    for value in ordered: groups[value['account']].add(value['reference'])
    if set(groups) != {f'account-{i:03}' for i in range(92)} or any(len(values) != 1 for values in groups.values()):
        raise ValueError('Exactly92 constant-reference ordinal account groups required')
    for label, expected in COUNTS.items():
        if (sum(v['reference'] == label for v in ordered) != expected['clips'] or
                sum(next(iter(values)) == label for values in groups.values()) != expected['accounts']):
            raise ValueError('Public ordinal per-label support differs from frozen830/92 cohort')
    return ordered


def prediction_matrix(rows, method, threshold, *, contrast):
    values = [row['methods'][method] if contrast else row for row in rows]
    p = np.asarray([value.get('probabilities') for value in values], dtype=float)
    if p.shape != (830, 2) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(1), 1, atol=1e-6, rtol=0):
        raise ValueError('Invalid complete calibrated external probability matrix')
    if any(not isinstance(value.get('accepted'), bool) or value['accepted'] != bool(prob.max() >= threshold) for value, prob in zip(values, p)):
        raise ValueError('External accepted flags differ from the stored fixed threshold')
    return p


def verify_predictions(rows, p, summary, threshold):
    y = np.asarray([LABELS.index(row['reference']) for row in rows]); groups = [row['account'] for row in rows]
    actual = detection_metrics(y, p, groups, LABELS)
    deployed = deployed_detection_metrics(y, p, groups, LABELS, threshold)
    for name, values in (('closed', actual), ('deployed', deployed)):
        for key in ('speaker_balanced_macro_f1', 'balanced_accuracy', 'accuracy'):
            same(summary[name][key], values[key])
        for label in LABELS: same(summary[name]['per_class_recall'][label], values['per_class_recall'][label])
    same(summary['deployed']['coverage'], deployed['coverage'])
    same(summary['deployed']['accepted_only_accuracy'], deployed['accepted_only_accuracy'])
    for key in ('accepted_clips','abstained_clips','accepted_speakers'):same(summary['deployed'][key],deployed[key])
    return y, np.asarray(groups)


def _macro_f1(y, prediction, weights):
    columns = np.where(prediction < 0, 2, prediction)
    matrix = np.bincount(y*3+columns, weights=weights, minlength=6).reshape(2, 3)
    tp = np.diag(matrix[:, :2]); denominator = matrix.sum(1) + matrix[:, :2].sum(0)
    return float(np.divide(2*tp, denominator, out=np.zeros(2), where=denominator > 0).mean())


def _bootstrap_draw(strata, indices, rng):
    chosen, weights = [], []
    for label in sorted(strata):
        candidates = strata[label]
        for group in rng.choice(candidates, len(candidates), replace=True):
            ix = indices[group]; chosen.extend(ix)
            # Each repeated copy receives its own full unit account weight.
            weights.extend([1/len(ix)]*len(ix))
    return np.asarray(chosen, dtype=int), np.asarray(weights)


def paired_differences(y, groups, probabilities, thresholds, *, resamples=1000, seed=42):
    if set(probabilities) != set(METHODS) or set(thresholds) != set(METHODS) or resamples < 1:
        raise ValueError('All three matched finalists required for every predeclared pair')
    y, groups = np.asarray(y), np.asarray(groups)
    indices = {group: np.flatnonzero(groups == group) for group in sorted(set(groups))}; strata = defaultdict(list)
    for group, ix in indices.items():
        labels = set(y[ix])
        if len(labels) != 1: raise ValueError('Mixed reference labels within a public account')
        strata[int(y[ix[0]])].append(group)
    if set(strata) != {0, 1}: raise ValueError('Both fixed reference-label strata required')
    predictions = {}
    for method in METHODS:
        p = probabilities[method]; closed = p.argmax(1); deployed = closed.copy(); deployed[p.max(1) < thresholds[method]] = -1
        predictions[method] = dict(closed=closed, deployed=deployed)
    original = speaker_weights(groups)
    point = {method: {kind: _macro_f1(y, values, original) for kind, values in predictions[method].items()} for method in METHODS}
    samples = {(a, b, kind): [] for a, b in PAIRS for kind in ('closed', 'deployed')}; rng = np.random.default_rng(seed)
    for _ in range(resamples):
        ix, weights = _bootstrap_draw(strata, indices, rng)
        scores = {method: {kind: _macro_f1(y[ix], values[ix], weights) for kind, values in predictions[method].items()} for method in METHODS}
        for a, b, kind in samples: samples[(a, b, kind)].append(scores[a][kind] - scores[b][kind])
    return [dict(a=a, b=b, metric=kind+'_macro_f1', a_value=point[a][kind], b_value=point[b][kind],
        a_minus_b=point[a][kind]-point[b][kind], low=float(np.quantile(values, .025)), high=float(np.quantile(values, .975)),
        resamples=resamples, seed=seed, unit='source account', stratified_by_reference_label=True,
        paired_draws_shared_across_all_models=True, repeated_cluster_copies_weighted_independently=True)
        for (a, b, kind), values in samples.items()]


def model_summary(value, threshold):
    threshold = number(threshold, upper=1.01)
    return dict(threshold=threshold,
        closed=validate_metrics(value.get('closed_set_metrics', {}), deployed=False, threshold=threshold),
        deployed=validate_metrics(value.get('deployed_metrics', {}), deployed=True, threshold=threshold),
        closed_interval=interval(value.get('closed_set_interval'), deployed=False, threshold=threshold),
        deployed_interval=interval(value.get('deployed_interval'), deployed=True, threshold=threshold))


def prepare(main_path, contrast_path, *, resamples=1000):
    main, contrast = read_committed_json(main_path), read_committed_json(contrast_path)
    if (main.get('schema') != 'chosen-national-voxforge-result-v1' or main.get('status') != 'completed' or
            contrast.get('schema') != 'external-primary-contrast-result-v1' or contrast.get('status') != 'completed' or
            contrast.get('quality_scored') is not True or set(contrast.get('methods', {})) != set(METHODS)):
        raise ValueError('Completed main830 challenge and all three matched primary comparisons required')
    if any(value.get('whole_cohort_clips') != 830 or value.get('accounts') != 92 or value.get('pt_PT_accounts') != 2 for value in (main, contrast)):
        raise ValueError('Exact whole830/92/twoPT external support required')
    plan = bound(contrast['plan']); freeze = bound(plan['external_freeze'])
    primary_selection = bound(plan['primary_selection'])
    if (plan.get('schema') != 'external-primary-contrast-plan-v1' or plan.get('methods') != list(METHODS) or
            plan.get('cohort', {}).get('by_label') != COUNTS or plan['cohort'].get('labels') != LABELS or
            main.get('freeze_sha256') != plan['external_freeze']['sha256'] or main.get('artifact_sha256') != freeze.get('artifact_sha256') or
            plan['cohort'].get('identity') != freeze.get('challenge_identity') or
            plan['cohort'].get('ordered_id_digest') != freeze.get('ordered_challenge_id_digest') or
            contrast.get('labels') != LABELS or contrast.get('selection_changed') is not False or
            main.get('selection_changed') is not False or contrast.get('policy_retrained') is not False or
            contrast.get('calibration_refitted') is not False):
        raise ValueError('External sources, frozen population or no-reselection policy differ')
    if (primary_selection.get('finalists') != list(METHODS) or primary_selection.get('test_recipe', {}).get('labeled_fraction') != .8 or
            freeze.get('header_audit', {}).get('by_label') != COUNTS or freeze['header_audit'].get('clips') != 830 or
            freeze['header_audit'].get('accounts') != 92 or freeze.get('artifact_expected', {}).get('labels') != LABELS or
            main.get('policy_retrained') is not False or contrast.get('frontend_recomputed') is not False or
            contrast.get('source_audio_opened') is not False or contrast.get('forbidden_calls') != {}):
        raise ValueError('Primary/context/source or strict cache-only policy differs')
    audits = contrast.get('component_cache_audit', [])
    if (len(audits) != 4 or {item.get('feature') for item in audits} != set(plan.get('component_identities', {})) or
            any(item.get('computed') != 0 or item.get('cache_hits') != 830 or item.get('rows') != 830 or
                item.get('identity') != plan['component_identities'][item['feature']] for item in audits)):
        raise ValueError('Whole830 all-hit cache provenance for all four components required')
    context = contrast.get('main_deployment_context', {})
    if (context.get('result') != binding(main_path) or context.get('labeled_fraction') != 1. or
            context.get('metrics_not_pooled') is not True): raise ValueError('Chosen budget1 context must stay separately bound')
    source_selection = bound(dict(path=freeze['test_selection'], sha256=freeze['test_selection_sha256']))
    if source_selection.get('finalists') != ['D38'] or source_selection.get('test_recipe', {}).get('labeled_fraction') != 1.:
        raise ValueError('Chosen external context is not the separately frozen D38 budget1 artifact')
    models = {}; matched = None
    for method in METHODS:
        value = contrast['methods'][method]; candidate = plan['candidates'][method]
        if (value.get('artifact_sha256') != candidate['artifact']['sha256'] or value.get('labeled_fraction') != .8 or
                value.get('seed') != 42 or value.get('duration_seconds') != 10 or
                value.get('threshold') != candidate['expected']['abstention_threshold']['threshold']):
            raise ValueError('Matched primary artifact/budget/seed/threshold differs')
        population = candidate['matched_population']
        if matched is not None and population != matched: raise ValueError('Primary training/calibration/canonical population differs')
        matched = population; models[method] = model_summary(value, value['threshold'])
        models[method]['artifact_sha256'] = value['artifact_sha256']
    if (contrast.get('training_digest') != matched.get('training_digest') or
            contrast.get('calibration_identity') != plan['candidates']['D38']['expected']['calibration_identity']):
        raise ValueError('Actual matched training/calibration identity differs')
    if main.get('threshold') != freeze['artifact_expected']['abstention_threshold']['threshold']:
        raise ValueError('Chosen context threshold differs from its frozen artifact')
    main_summary = model_summary(main, main['threshold'])
    primary_rows = ordinal_predictions(contrast.get('anonymous_predictions'), contrast=True)
    main_rows = ordinal_predictions(main.get('anonymous_predictions'), contrast=False)
    paired = []; paired_status = 'skipped: public primary ordinal predictions unavailable; marginal intervals are not paired'
    alignment = None
    if primary_rows is not None:
        if main_rows is not None and [(r['row'], r['account'], r['reference']) for r in main_rows] != [(r['row'], r['account'], r['reference']) for r in primary_rows]:
            raise ValueError('Main context and primary public ordinal population/alignment differ')
        matrices = {}; thresholds = {method: models[method]['threshold'] for method in METHODS}
        for method in METHODS:
            matrices[method] = prediction_matrix(primary_rows, method, thresholds[method], contrast=True)
            y, groups = verify_predictions(primary_rows, matrices[method], models[method], thresholds[method])
        paired = paired_differences(y, groups, matrices, thresholds, resamples=resamples, seed=42)
        paired_status = 'measured from identical public ordinal source-account clusters, all3 predeclared pairs'
        alignment = digest([(r['row'], r['account'], r['reference']) for r in primary_rows])
    if main_rows is not None:
        p = prediction_matrix(main_rows, 'D38', main['threshold'], contrast=False)
        verify_predictions(main_rows, p, main_summary, main['threshold'])
    return dict(schema='external-national-comparison-report-v1', created_at=utcnow(), code_commit=revision(),
        renderer_source_sha256=sha(__file__), protocol_sha256=sha(PROTOCOL),
        sources=dict(main=binding(main_path), contrast=binding(contrast_path), plan=contrast['plan'], freeze=plan['external_freeze']),
        cohort=dict(clips=830, accounts=92, by_label=COUNTS, labels=LABELS, challenge_identity=plan['cohort']['identity']),
        matched_primary=dict(method_order=list(METHODS), labeled_fraction=.8, seed=42, duration_seconds=10,
            training_digest=matched['training_digest'], canonical_evaluation_digest=matched['evaluation_digest'],
            calibration_identity=contrast['calibration_identity'], models=models),
        chosen_context=dict(method='D38', labeled_fraction=1., separately_reported=True, fair_matched_budget_method_comparison=False,
            artifact_sha256=main['artifact_sha256'], **main_summary),
        paired_status=paired_status, paired=paired, public_ordinal_alignment_digest=alignment,
        model_selection_changed=False, audio_private_data_models_or_caches_opened=False,
        interpretation='Exploratory external broad-variety source shift; fixed choices and thresholds. Only two pt-PT source accounts; not92 verified unique people or30 dialects. Paired intervals have no multiplicity correction and imply no deployment reselection.')


def save(fig, path):
    import matplotlib.pyplot as plt
    for extension in ('png', 'svg'): fig.savefig(path.with_suffix('.'+extension), dpi=175, bbox_inches='tight')
    plt.close(fig)


def render(value, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root = Path(output)
    if root.exists(): raise FileExistsError('Preserve earlier external report; choose a fresh output directory')
    root.mkdir(parents=True); models = value['matched_primary']['models']; source = []
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout='constrained');accepted_label_used=False
    for index, method in enumerate(METHODS):
        row = models[method]
        for offset, kind, color in ((-.10, 'closed', '#366a92'), (.10, 'deployed', '#26735e')):
            axes[0].plot(index+offset, row[kind]['speaker_balanced_macro_f1'], 'o', color=color,
                         label=kind if index == 0 else None)
            interval = row[kind+'_interval']
            if interval: axes[0].vlines(index+offset, interval['low'], interval['high'], color=color)
        deployed = row['deployed']; axes[1].bar(index-.12, deployed['accuracy'], .24, color='#26735e',label='all-reference deployed accuracy' if index == 0 else None)
        axes[1].bar(index+.12, deployed['coverage'], .24,color='#b49c69',label='coverage' if index == 0 else None)
        if deployed['accepted_only_accuracy'] is not None:
            axes[1].plot(index, deployed['accepted_only_accuracy'], 'ko', label='accepted-only accuracy' if not accepted_label_used else None)
            accepted_label_used=True
        else: axes[1].annotate('none accepted', (index, .02), rotation=90, ha='center', fontsize=8)
        source.append(dict(track='matched_primary', method=method, budget=.8, closed_f1=row['closed']['speaker_balanced_macro_f1'],
            closed_ci_low=(row['closed_interval'] or {}).get('low'),closed_ci_high=(row['closed_interval'] or {}).get('high'),
            deployed_f1=deployed['speaker_balanced_macro_f1'],deployed_ci_low=(row['deployed_interval'] or {}).get('low'),
            deployed_ci_high=(row['deployed_interval'] or {}).get('high'),deployed_accuracy=deployed['accuracy'],
            coverage=deployed['coverage'],accepted_only_accuracy=deployed['accepted_only_accuracy'],threshold=row['threshold']))
        source[-1].update(accepted_accounts=deployed['accepted_speakers'],accepted_clips=deployed['accepted_clips'])
    for axis in axes[:2]: axis.set(xticks=range(3), xticklabels=METHODS, ylim=(0,1.03)); axis.legend(fontsize=8, loc='lower left')
    axes[0].set(ylabel='Account-weighted macro-F1', title='Original finalists, budget 0.8; saved marginal CIs')
    axes[1].set(ylabel='Account-weighted fraction', title='Fixed stored threshold; rejection counts wrong')
    if value['paired']:
        for index, pair in enumerate(value['paired']):
            color = '#366a92' if pair['metric'].startswith('closed') else '#26735e'
            axes[2].hlines(index,pair['low'],pair['high'],color=color);axes[2].plot(pair['a_minus_b'],index,'o',color=color)
        axes[2].set(yticks=range(len(value['paired'])),yticklabels=[p['a']+'−'+p['b']+' '+p['metric'].split('_')[0] for p in value['paired']],
                    xlabel='Paired macro-F1 difference (positive favors first)',title='All three predeclared pairs; no multiplicity correction')
        axes[2].axvline(0,color='black',linewidth=.8)
    else:
        axes[2].text(.5,.5,'Paired intervals unavailable\nNo matched public ordinal predictions',ha='center',va='center',transform=axes[2].transAxes);axes[2].set_axis_off()
    fig.suptitle('External: 830 clips, 92 source accounts • BR: 814 clips/90 accounts; PT: 16 clips/2 accounts • no reselection')
    save(fig,root/'matched-primary')
    fig, axes = plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for axis,method in zip(axes,METHODS):
        matrix=np.asarray(models[method]['deployed']['confusion_matrix']);normalized=matrix/matrix.sum(1,keepdims=True)
        image=axis.imshow(normalized,vmin=0,vmax=1,cmap='Blues')
        axis.set(xticks=range(3),xticklabels=[*LABELS,'abstain'],yticks=range(2),yticklabels=LABELS,title=method+' budget 0.8')
        for (i,j),number in np.ndenumerate(normalized):axis.text(j,i,f'{number:.3f}',ha='center',va='center',color='white' if number>.6 else 'black')
    fig.suptitle('Fixed-threshold row-normalized account-weighted confusion • only two pt-PT accounts');save(fig,root/'matched-deployment-confusion')
    context=value['chosen_context'];fig,axis=plt.subplots(figsize=(7,4),layout='constrained')
    names=['closed macro-F1','deployed macro-F1','all-reference accuracy','coverage']
    axis.bar(names,[context['closed']['speaker_balanced_macro_f1'],context['deployed']['speaker_balanced_macro_f1'],context['deployed']['accuracy'],context['deployed']['coverage']],color='#86654a')
    for index, name in enumerate(('closed_interval','deployed_interval')):
        if context[name]: axis.vlines(index,context[name]['low'],context[name]['high'],color='black')
    axis.set(ylim=(0,1.03),ylabel='Account-weighted score/fraction',title='Chosen D38, budget 1.0: separate deployment context\nDifferent training budget; not a fair method-effect comparison')
    axis.tick_params(axis='x',rotation=20);save(fig,root/'chosen-context-separate')
    source.append(dict(track='chosen_context_separate',method='D38',budget=1.,closed_f1=context['closed']['speaker_balanced_macro_f1'],
        closed_ci_low=(context['closed_interval'] or {}).get('low'),closed_ci_high=(context['closed_interval'] or {}).get('high'),
        deployed_f1=context['deployed']['speaker_balanced_macro_f1'],deployed_ci_low=(context['deployed_interval'] or {}).get('low'),
        deployed_ci_high=(context['deployed_interval'] or {}).get('high'),deployed_accuracy=context['deployed']['accuracy'],coverage=context['deployed']['coverage'],
        accepted_only_accuracy=context['deployed']['accepted_only_accuracy'],threshold=context['threshold']))
    source[-1].update(accepted_accounts=context['deployed']['accepted_speakers'],accepted_clips=context['deployed']['accepted_clips'])
    for row in source:
        item = value['sources']['contrast' if row['track']=='matched_primary' else 'main']
        row.update(source_result=item['path'],source_result_sha256=item['sha256'],
                   artifact_sha256=models[row['method']]['artifact_sha256'] if row['track']=='matched_primary' else context['artifact_sha256'])
    for name,rows in (('aggregate-source.csv',source),('paired-source.csv',value['paired'])):
        with (root/name).open('w',newline='') as stream:
            if rows:writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write_json(root/'report.json',value)
    per_label=[]
    for method in METHODS:
        for label in LABELS:
            per_label.append(dict(track='matched_primary',method=method,budget=.8,label=label,
                source_clips=COUNTS[label]['clips'],source_accounts=COUNTS[label]['accounts'],
                closed_recall=models[method]['closed']['per_class_recall'][label],
                deployed_recall=models[method]['deployed']['per_class_recall'][label],
                source_result=value['sources']['contrast']['path'],source_result_sha256=value['sources']['contrast']['sha256']))
    for label in LABELS:
        per_label.append(dict(track='chosen_context_separate',method='D38',budget=1.,label=label,
            source_clips=COUNTS[label]['clips'],source_accounts=COUNTS[label]['accounts'],
            closed_recall=context['closed']['per_class_recall'][label],deployed_recall=context['deployed']['per_class_recall'][label],
            source_result=value['sources']['main']['path'],source_result_sha256=value['sources']['main']['sha256']))
    with (root/'per-label-source.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(per_label[0]));writer.writeheader();writer.writerows(per_label)
    def score(x):return 'unmeasured' if x is None else f'{x:.4f}'
    def with_ci(row,kind):
        point=score(row[kind]['speaker_balanced_macro_f1']);ci=row[kind+'_interval']
        return point+(f" [{ci['low']:.4f}, {ci['high']:.4f}]" if ci else ' [CI unmeasured]')
    def selective(x):return 'undefined (none accepted)' if x is None else score(x)
    lines=['# External national-source comparison','','Exploratory reserved VoxForge source shift; all830 clips/92 source accounts, including only **two pt-PT accounts**. Account aliases are grouping proxies, not proof of unique people. No method is ranked, promoted or reselected from these outcomes.','',
           '## Matched original primary finalists: budget.8, seed42,10s','','| Method | Closed macro-F1 [95% account CI] | Deployed macro-F1 [95% account CI] | Deployed accuracy | Coverage | Accepted-only accuracy | Accepted accounts |','|---|---:|---:|---:|---:|---:|---:|']
    for method in METHODS:
        row=models[method];d=row['deployed'];lines.append(f"| {method} | {with_ci(row,'closed')} | {with_ci(row,'deployed')} | {score(d['accuracy'])} | {score(d['coverage'])} | {selective(d['accepted_only_accuracy'])} | {d['accepted_speakers']} |")
    lines+=['','![Matched primary results](matched-primary.png)','','![Fixed-threshold confusion](matched-deployment-confusion.png)','',
            'All fixed-threshold rejections remain errors on the full reference cohort. Accepted-only accuracy is undefined when none are accepted, never perfect selective accuracy. Saved marginal account-bootstrap CIs are distinct from the separately computed paired differences.','',
            value['paired_status']+'. Paired contrasts use all three predeclared pairs, identical label-stratified account draws per pair/model, and independently weighted repeated copies. Percentile intervals are descriptive; no multiple-comparison correction or broad-population precision is claimed.','',
            '## Chosen deployment: separate budget1.0 context','','![Chosen context](chosen-context-separate.png)','','The chosen D38 artifact used a different labeled training budget. Its source is linked separately and not pooled into the fair matched.8 method contrast or any cross-budget paired hypothesis test. Neither track changes the already frozen deployment choice.','',
            f"Chosen D38 budget1.0: closed macro-F1 {with_ci(context,'closed')}; deployed macro-F1 {with_ci(context,'deployed')}; all-reference accuracy {score(context['deployed']['accuracy'])}; coverage {score(context['deployed']['coverage'])}; accepted-only accuracy {selective(context['deployed']['accepted_only_accuracy'])}.",'',
            '## Sources and limits','','[Source/provenance JSON](report.json), [aggregate CSV](aggregate-source.csv), [paired CSV](paired-source.csv). Source paths and SHA bindings preserve the original public measurements; no audio, private cohort/cache, trained head or manifest was opened.','',
            'Source labels and supplied account keys are nonexpert proxies. Exact publisher keys/bytes do not prove different people, and upstream foundation pretraining membership is unaudited. Two pt-PT accounts and source shift limit inference; this is not30-dialect recognition. GPL source speech stays separately licensed and private. Cached head timing is not frontend/deployment latency.']
    (root/'README.md').write_text('\n'.join(lines)+'\n');return value


def generate(main, contrast, output): return render(prepare(main,contrast,resamples=1000),output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('main');parser.add_argument('contrast');parser.add_argument('--output',required=True)
    args=vars(parser.parse_args());generate(**args)
