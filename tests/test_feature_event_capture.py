"""Synthetic event ownership checks; no real audio, neural forward or downloads."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from active_fixture import fixture
from ptdialect import features, runner
from ptdialect.feature_event_capture import capture_feature_events


class FeatureEventCaptureControls(unittest.TestCase):
    def test_owned_append_excludes_foreign_global_entries_and_preserves_other_opens(self):
        original = Path.open
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            target = cache / 'events.jsonl'
            target.write_text('{"foreign":"before"}\n')
            with capture_feature_events(cache, 'fixture') as capture:
                with target.open('a') as stream:
                    stream.write('{"identity":{"feature":"own"}}\n')
                # Bypass the process-local patch as an unrelated process would.
                with original(target, 'a') as stream:
                    stream.write('{"foreign":"during"}\n')
                self.assertIn('during', target.read_text())
                unrelated = cache / 'unrelated.jsonl'
                unrelated.write_text('ordinary write')
                with (cache / '.model.lock').open('a') as stream:
                    stream.write('ordinary lock file')
                snapshot = capture.snapshot()
            self.assertEqual(snapshot['feature_events'], [{'identity': {'feature': 'own'}}])
            self.assertEqual(snapshot['feature_event_log']['sha256'], hashlib.sha256(capture.path.read_bytes()).hexdigest())
            self.assertEqual(target.read_text(), '{"foreign":"before"}\n{"foreign":"during"}\n')
            self.assertEqual(unrelated.read_text(), 'ordinary write')
            self.assertIs(Path.open, original)

    def test_failure_and_nested_scope_restore_without_merging_or_truncating(self):
        original = Path.open
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            target = cache / 'events.jsonl'
            target.write_text('preserved\n')
            with self.assertRaisesRegex(RuntimeError, 'fixture failure'):
                with capture_feature_events(cache, 'failure') as capture:
                    with self.assertRaisesRegex(RuntimeError, 'Nested'):
                        with capture_feature_events(cache, 'nested'):
                            pass
                    with self.assertRaisesRegex(ValueError, 'append'):
                        target.open('w')
                    with target.open('a') as stream:
                        stream.write('{"partial":true}\n')
                    raise RuntimeError('fixture failure')
            self.assertIs(Path.open, original)
            self.assertEqual(capture.snapshot()['feature_events'], [{'partial': True}])
            self.assertEqual(target.read_text(), 'preserved\n')
            with capture_feature_events(cache, 'after') as second:
                self.assertNotEqual(capture.path, second.path)

    def test_real_scalar_and_recursive_fusion_cached_writers_are_all_owned(self):
        records = [dict(id='synthetic', path='unopened.wav', duration=1)]
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            identities = {name: {'feature': name, 'fixture': True} for name in ('mfcc', 'xlsr', 'wavlm', 'whisper')}
            for name, identity in identities.items():
                segment = json.dumps({'start': 0, 'end': None}, sort_keys=True)
                key = hashlib.sha256((json.dumps(identity, sort_keys=True) + 'c' * 64 + segment).encode()).hexdigest()
                np.savez_compressed(cache / (key + '.npz'), features=np.zeros(sum(features.FEATURE_BLOCKS[name]), dtype=np.float32))
            with patch.object(features, '_identity', side_effect=lambda name: identities[name]), \
                 patch.object(features, '_digest', return_value='c' * 64), \
                 patch.object(features, '_audio', side_effect=AssertionError('no audio')), \
                 patch.object(features, '_FrozenEncoder', side_effect=AssertionError('no encoder')):
                with capture_feature_events(cache, 'real-writers') as capture:
                    scalar, _ = features.build_features(records, 'mfcc', cache)
                    fusion, _ = features.build_features(records, 'multi_encoder', cache)
            events = capture.snapshot()['feature_events']
            self.assertEqual(scalar.shape, (1, 140))
            self.assertEqual(fusion.shape, (1, 5120))
            self.assertEqual([event['identity']['feature'] for event in events], list(identities))
            self.assertTrue(all(event['computed'] == 0 and event['cache_hits'] == 1 for event in events))
            self.assertFalse((cache / 'events.jsonl').exists())

    def test_runner_embeds_only_owned_events_even_with_foreign_process_write(self):
        rows, vectors = fixture()
        original_open = Path.open
        def build(records, name, cache):
            cache.mkdir(parents=True, exist_ok=True)
            with original_open(cache / 'events.jsonl', 'a') as stream:
                stream.write(json.dumps({'identity': {'feature': 'foreign'}}) + '\n')
            with (cache / 'events.jsonl').open('a') as stream:
                stream.write(json.dumps({'identity': {'feature': name}, 'rows': len(records), 'computed': 0}) + '\n')
            return np.stack([vectors[row['id']] for row in records]), [row['id'] for row in records]
        prior = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                with patch.object(runner, 'read_jsonl', return_value=rows), \
                     patch.object(runner, 'revision', return_value='synthetic-source'), \
                     patch.object(runner, 'summary', return_value={label: {'primary_eligible': True} for label in ('A', 'B')}), \
                     patch.object(runner, 'build_features', side_effect=build):
                    result, _ = runner.experiment('synthetic-unopened', 'D02')
                self.assertEqual(result['status'], 'completed', result.get('error'))
                self.assertEqual(result['feature_identities'], [{'feature': 'mfcc'}])
                self.assertEqual(len(result['feature_events']), 1)
                self.assertEqual(result['feature_event_log']['event_count'], 1)
                self.assertEqual(json.loads(Path('.artifacts/features/events.jsonl').read_text())['identity']['feature'], 'foreign')
            finally:
                os.chdir(prior)


if __name__ == '__main__':
    unittest.main()
