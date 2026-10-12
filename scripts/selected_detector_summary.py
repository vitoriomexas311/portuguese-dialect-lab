"""Summarize already frozen deployment choices; never rank by test scores."""
from collections import Counter
import argparse
import hashlib
from pathlib import Path

from ptdialect.io import read_committed_json, revision, utcnow, write_json

SOURCE = 'results/final-detectors/source-tables.json'
CHOICES = {
    'Brazilian vs European Portuguese': 'results/full-label/d1ce61daf2303fc5/deployment-test-budget-1.0.json',
    'Five Brazilian regional self-reports': 'results/augmentation/9406cfd17fffa63f/final-deployment-test.json',
    'Sao Paulo state vs South Brazil': 'results/full-label/933fc651b696419b/deployment-test-budget-1.0.json',
}


def write_index():
    source = read_committed_json(SOURCE)
    groups = {}
    for group in source['groups']:
        groups.setdefault(group['selection_file'], []).append(group)
    lines = ['# Frozen detector figure index', '',
        'Start with the [three selected detectors](../selected-detectors/README.md). This index covers every frozen finalist, label budget and data-choice view. It does not choose models from test scores.', '',
        'Each PNG has an SVG with the same basename. The star marks the model selected on development data. Thirty-second panels explicitly record unavailable evidence; they contain no measured thirty-second accuracy.', '',
        '| Task | Freeze / label budget | Cap | Status | Canonical seed 42 | Shared-test seed stability | Fixed winner confusion |',
        '|---|---|---:|---|---|---|---|']
    for selection, members in sorted(groups.items()):
        actual = next(g for g in members if g['seeds']['42']['status'] == 'completed')
        labels = actual['seeds']['42']['labels']
        task = ('Brazil / Portugal' if set(labels) == {'pt-BR','pt-PT'} else
                'Five Brazilian regional labels' if len(labels) == 5 else 'Sao Paulo state / South Brazil')
        name = ('Original finalists' if '/selections/' in selection else
                'Final data choice' if '/augmentation/' in selection else 'Label-budget comparison')
        budget = actual['template']['labeled_fraction']
        for duration in sorted({g['template']['duration'] for g in members}):
            subset = [g for g in members if g['template']['duration'] == duration]
            states = {v['status'] for g in subset for v in g['seeds'].values()}
            if len(states) != 1:
                raise ValueError('Incomplete mixed-status group cannot be catalogued as complete')
            state = next(iter(states))
            folder = subset[0]['selection_sha256'][:16]
            links = []
            for stem, title in (('seed42','scores / intervals'),('seed-stability','three seeds'),
                                ('frozen-winner-confusion','abstention column')):
                relative = f'{folder}/{stem}-{duration}s.png'
                if not (Path('results/final-detectors') / relative).is_file():
                    raise ValueError('Missing inspected figure: ' + relative)
                links.append(f'[{title}]({relative})')
            lines.append(f'| {task} | {name}, {budget:g} ([freeze](../../{selection})) | {duration} s | {state} | ' + ' | '.join(links) + ' |')
    lines += ['',
        'The original finalist sets contain three methods each. Budget/data-choice views reuse test populations and often the same recipes, so additional panels are not independent replications. Accepted-only accuracy is undefined when coverage is zero. Fixed-threshold all-reference scoring counts abstentions as errors.', '',
        'See the [aggregate provenance and shared-population audit](source-tables.json), [per-seed metrics](seed-metrics.csv), [stability table](seed-stability.csv), and [visual/numeric QA](../../docs/audits/final-detector-figure-QA.md).']
    Path('results/final-detectors/INDEX.md').write_text('\n'.join(lines) + '\n')
    print('results/final-detectors/INDEX.md')


def main():
    source = read_committed_json(SOURCE)
    if source['schema'] != 'frozen-final-detector-report-v1':
        raise ValueError('Require the completed frozen detector aggregate')
    rows = []
    for task, selection in CHOICES.items():
        freeze = read_committed_json(selection)
        for duration in (3, 10):
            groups = [g for g in source['groups'] if g['selection_file'] == selection
                      and g['template']['duration'] == duration and g['is_frozen_validation_winner']]
            if len(groups) != 1:
                raise ValueError('Missing or duplicate exact preselected task/duration')
            group = groups[0]
            value = group['seeds']['42']
            if value['status'] != 'completed' or group['validation_winner'] != freeze['validation_winner']:
                raise ValueError('Require actual completed canonical seed42 chosen on DEV')
            rows.append(dict(task=task, selection=selection, method=group['validation_winner'],
                duration_cap_seconds=duration, labeled_fraction=group['template']['labeled_fraction'],
                training_clips=value['training_clips'], training_groups=value['training_groups'],
                test_clips=value['support']['clips'], test_groups=value['support']['groups'],
                scores=value['scores'], closed_interval=value['closed_interval']['value'],
                deployed_interval=value['deployed_interval']['value'],
                stored_threshold=value['abstention_threshold']['threshold'],
                model_artifact_sha256=value['model_artifact_sha256'], actual_evidence=value['evidence']))
    statuses = Counter(s['status'] for g in source['groups'] for s in g['seeds'].values())
    if statuses != {'completed': 96, 'unavailable': 27}:
        raise ValueError('The declared frozen grid has not reached its exact completion state')
    result = dict(schema='selected-detector-summary-v1', status='completed', created_at=utcnow(),
        code_commit=revision(), source=SOURCE, source_sha256=hashlib.sha256(Path(SOURCE).read_bytes()).hexdigest(),
        selection_rule='Copy the previously committed deployment choices; canonical seed42/10, no test ranking.',
        canonical_grid_status_counts=dict(statuses), rows=rows)
    directory = Path('results/selected-detectors')
    write_json(directory / 'summary.json', result)
    lines = ['# Selected detector results', '',
        'Country-variety recognition is measurable here. Reliable fine regional recognition remains unresolved; this research does not establish a 30-dialect detector.', '',
        'The table copies the models and label budgets selected on development data before test access. These are canonical seed 42 results with audio capped at 10 seconds. Macro-F1 and coverage use equal total weight per supplied contributor account; accounts are grouping proxies, not independently verified unique people.', '',
        '| Task | Frozen model | Test clips / accounts | Closed-set macro-F1 (95% interval) | Deployed macro-F1 | Coverage |',
        '|---|---|---:|---:|---:|---:|']
    for row in rows:
        if row['duration_cap_seconds'] != 10:
            continue
        score, ci = row['scores'], row['closed_interval']
        lines.append(f"| {row['task']} | {row['method']} | {row['test_clips']} / {row['test_groups']} | {score['closed_f1']:.3f} ({ci['low']:.3f}–{ci['high']:.3f}) | {score['deployed_f1']:.3f} | {score['coverage']:.2%} |")
    lines += ['', 'Closed-set F1 forces a prediction among the known labels. Deployed scoring applies the stored development-selected threshold and counts abstentions as errors. Both regional policies reject every test clip: deployed F1 and coverage are zero, while accepted-only accuracy and risk are undefined. No threshold was changed after viewing test results.', '',
        'D38 combines four independently fitted audio-representation heads (XLS-R, WavLM, Whisper-small and the Qwen audio tower); D27 uses the first three. Country-variety and broad regional categories do not establish fine speech-community coverage. Model-weight licenses differ; consult the [license audit](../../docs/models/license-audit.md).', '',
        '| Task | 3 s cap F1 | 10 s cap F1 |', '|---|---:|---:|']
    for task in CHOICES:
        values = {r['duration_cap_seconds']:r for r in rows if r['task'] == task}
        lines.append(f"| {task} | {values[3]['scores']['closed_f1']:.3f} | {values[10]['scores']['closed_f1']:.3f} |")
    lines += ['',
        f"The complete frozen grid contains {statuses['completed']} completed test fits and {statuses['unavailable']} unavailable method/seed/30-second cells. Repeated budgets, seeds and data-choice views share test populations; these are not independent replications. Thirty-second accuracy is unmeasured because no natural test clip reaches 30 seconds. No padding or concatenation was used to fabricate a 30-second benchmark.", '',
        'Saved intervals use 1,000 account bootstrap resamples stratified by reference label, conditional on the trained recipe. They do not correct adaptive development selection, annotation error or pretrained-model exposure. Foundation pretraining membership is unaudited. These short volunteered read-speech tests do not establish spontaneous-conversation, unseen-community or worldwide accuracy.', '',
        'Inspect the [complete frozen test tables, intervals, seed stability and figures](../final-detectors/README.md), [confidence and account-error diagnostics](../calibration-errors/README.md), [worldwide support matrix](../coverage/README.md), and [matched development data-growth comparisons](../development-growth/README.md). The independent-source challenge and downstream ASR/English reports remain separate evidence.']
    (directory / 'README.md').write_text('\n'.join(lines) + '\n')
    print(directory / 'README.md')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index-only', action='store_true')
    if parser.parse_args().index_only:
        write_index()
    else:
        main()
