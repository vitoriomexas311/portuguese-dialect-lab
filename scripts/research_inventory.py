"""Inventory committed evidence records without opening private inputs or models.

Counts describe records, not independent experiments or statistical replications.
Rerun after the final evidence commit; live/untracked outputs are excluded.
"""
from collections import Counter
import json
from pathlib import Path
import subprocess


def main():
    paths = subprocess.check_output(['git', 'ls-files', '-z'], text=True).split('\0')
    paths = [Path(p) for p in paths if p]
    experiments, active = [], []
    for path in paths:
        if path.suffix != '.json':
            continue
        if path.parts[:2] == ('results', 'experiments'):
            # Read the committed bytes, even if a resumable job is updating its file.
            value = json.loads(subprocess.check_output(['git', 'show', 'HEAD:' + path.as_posix()]))
            if value.get('run_id') and value.get('method_id'):
                experiments.append(value)
        elif path.parts[:2] == ('results', 'active'):
            value = json.loads(subprocess.check_output(['git', 'show', 'HEAD:' + path.as_posix()]))
            if (value.get('strategy') and value.get('seed') is not None
                    and isinstance(value.get('rounds'), list) and value.get('simulation')):
                active.append(value)
    completed = [r for r in experiments if r.get('status') == 'completed']
    method_ids = sorted({r['method_id'] for r in completed})
    result = {
        'schema': 'committed-research-evidence-inventory-v1',
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'scope': 'Committed evidence records only; no private audio, text, features, artifacts or weights read.',
        'interpretation': 'Record counts include repeated recipes, seeds and shared cohorts. They are not counts of independent methods, datasets or replications.',
        'experiment_records': len(experiments),
        'unique_experiment_run_ids': len({r['run_id'] for r in experiments}),
        'experiment_status_counts': dict(sorted(Counter(r.get('status', 'missing') for r in experiments).items())),
        'completed_experiment_split_counts': dict(sorted(Counter(r.get('evaluation_split', 'missing') for r in completed).items())),
        'completed_method_ids': method_ids,
        'primary_configurations_completed': sum(f'D{i:02d}' in method_ids for i in range(1, 31)),
        'supplemental_configurations_completed': sum(f'D{i:02d}' in method_ids for i in range(31, 39)),
        'active_learning_records': len(active),
        'active_learning_status_counts': dict(sorted(Counter(r.get('status', 'missing') for r in active).items())),
        'tracked_markdown_files': sum(p.suffix.lower() == '.md' for p in paths),
        'tracked_png_figures': sum(p.suffix.lower() == '.png' for p in paths),
        'tracked_svg_figures': sum(p.suffix.lower() == '.svg' for p in paths),
        'tracked_csv_files': sum(p.suffix.lower() == '.csv' for p in paths),
        'commit_count': int(subprocess.check_output(['git', 'rev-list', '--count', 'HEAD'])),
    }
    output = Path('results/checkpoints/research-evidence-inventory.json')
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
