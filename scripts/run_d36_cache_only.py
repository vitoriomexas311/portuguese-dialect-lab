"""Private execution wrapper: raises on any encoder or waveform extraction call."""
import json
from unittest.mock import patch
from ptdialect import features
from ptdialect.runner import experiment

class CacheMissBlocked(RuntimeError):
    pass

def deny(*args, **kwargs):
    raise CacheMissBlocked('D36 strict cache-only guard: encoder/audio invocation forbidden')

for manifest, exploratory in [('.artifacts/data/benchmark-regional.jsonl', True),
                              ('.artifacts/data/benchmark.jsonl', False)]:
    with patch.object(features, '_FrozenEncoder', side_effect=deny), patch.object(features, '_audio', side_effect=deny):
        result, destination = experiment(manifest, 'D36', seed=42, train_limit=150, eval_limit=50,
                                        split='dev', allow_exploratory=exploratory, fit_seconds=300,
                                        bootstrap=0, duration=10, labeled_fraction=.8)
    print(json.dumps({'manifest': manifest, 'destination': str(destination), 'status': result['status'],
                      'code_commit': result['code_commit'], 'training_audit': result.get('training_audit'),
                      'metrics': result.get('metrics'), 'error': result.get('error')}, sort_keys=True), flush=True)
