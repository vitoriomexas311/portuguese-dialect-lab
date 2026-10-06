"""Checkpoint configuration guards use mocks only; no encoder downloads."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ptdialect import features, runner
from ptdialect.benchmark import benchmark_identity
from ptdialect.model_variants import normalize_overrides, scoped_feature_models
from ptdialect.io import digest


class ModelVariantTests(unittest.TestCase):
    def test_dimensions_nested_restoration_and_exception(self):
        dictionaries = (features.MODELS, features.FEATURE_BLOCKS, features.MODEL_REVISIONS)
        saved = tuple(dict(item) for item in dictionaries)
        duration = features.MAX_SECONDS
        with self.assertRaisesRegex(RuntimeError, 'fixture'):
            with scoped_feature_models({'whisper': 'openai/whisper-medium'}, 3):
                self.assertEqual(features.MODELS['whisper'], 'openai/whisper-medium')
                self.assertEqual(features.FEATURE_BLOCKS['whisper'], (2048,))
                self.assertEqual(features.MAX_SECONDS, 3)
                with scoped_feature_models({'whisper': 'openai/whisper-large-v3'}, 10):
                    self.assertEqual(features.FEATURE_BLOCKS['whisper'], (2560,))
                    features.MODEL_REVISIONS = {'fixture': 'a' * 40}
                self.assertEqual(features.FEATURE_BLOCKS['whisper'], (2048,))
                raise RuntimeError('fixture')
        for current, original, values in zip((features.MODELS, features.FEATURE_BLOCKS, features.MODEL_REVISIONS), dictionaries, saved):
            self.assertIs(current, original)
            self.assertEqual(current, values)
        self.assertEqual(features.MAX_SECONDS, duration)

    def test_runner_scope_and_restriction_precede_extraction(self):
        original = features.MODELS['whisper']
        def fake(*args):
            self.assertEqual(features.MODELS['whisper'], 'openai/whisper-medium')
            self.assertEqual(features.FEATURE_BLOCKS['whisper'], (2048,))
            self.assertEqual(args[-1], {'whisper': 'openai/whisper-medium'})
            raise RuntimeError('mock failure')
        with patch.object(runner, '_experiment', side_effect=fake):
            with self.assertRaisesRegex(RuntimeError, 'mock failure'):
                runner.experiment('unused', 'D11', whisper_model='openai/whisper-medium')
            with self.assertRaisesRegex(ValueError, 'restricted'):
                runner.experiment('unused', 'D27', whisper_model='openai/whisper-medium')
        self.assertEqual(features.MODELS['whisper'], original)
        for invalid in ({'whisper': 'medium'}, {'wavlm': 'openai/whisper-medium'}):
            with self.assertRaises(ValueError):
                normalize_overrides(invalid)

    def test_frozen_checkpoint_mismatch_blocks_before_features(self):
        # Synthetic metadata only, unrelated to any sealed real corpus.
        rows = [dict(id='fixture', dataset='fixture', speaker_id='fixture', recording_id='fixture',
                     label='A', split='train', duration=1)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / 'fixture.jsonl'; manifest.write_text(json.dumps(rows[0]) + '\n')
            selection = root / 'selection.json'
            selection.write_text(json.dumps(dict(finalists=['D11'], benchmark_identity=benchmark_identity(rows),
                test_recipe=dict(seeds=[42], duration_seconds=[10], labeled_fraction=.8,
                                 maximum_per_label_train=150, maximum_per_label_test=50, bootstrap_speaker_resamples=0),
                selected_feature_model_overrides={'D11': {'whisper': 'openai/whisper-medium'}})))
            with patch.object(features, 'build_features', side_effect=AssertionError('extraction forbidden')), \
                 patch.object(runner, 'read_committed_json', return_value=json.loads(selection.read_text())):
                result, _ = runner.experiment(manifest, 'D11', output_root=root / 'out', split='test', selection_file=selection)
            self.assertEqual(result['status'], 'blocked_data')
            self.assertIn('checkpoint differs', result['error'])

    def test_freeze_selects_one_checkpoint_per_method_and_records_recipe(self):
        rows = [dict(id=f'{part}-{label}', label=label, split=part, duration=1,
                     speaker_id=f'{part}-{label}', recording_id=f'{part}-{label}')
                for part in ('train', 'dev') for label in ('A', 'B')]
        train = [row for row in rows if row['split'] == 'train']
        dev = [row for row in rows if row['split'] == 'dev']
        base = dict(method_id='D11', feature='whisper', status='completed', evaluation_split='dev',
                    labels=['A', 'B'], training_digest=digest([r['id'] for r in train]),
                    evaluation_digest=digest([r['id'] for r in dev]), seed=42, condition_seconds=10,
                    labeled_fraction=.8, predict_seconds=.01, evaluation_audio_seconds=2)
        small = dict(base, run_id='small', started_at='1', metrics={'speaker_balanced_macro_f1': .6})
        identity = {'feature': 'whisper', 'model_id': 'openai/whisper-medium', 'revision': 'a' * 40}
        medium = dict(base, run_id='medium', started_at='2', metrics={'speaker_balanced_macro_f1': .7},
                      feature_model_overrides={'whisper': 'openai/whisper-medium'},
                      feature_override_helper_sha256='fixture-helper', feature_identities=[identity])
        prior = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                root = Path('results/experiments/D11'); root.mkdir(parents=True)
                for row in (small, medium):
                    (root / (row['run_id'] + '.json')).write_text(json.dumps(row))
                with patch.object(runner, 'read_jsonl', return_value=rows), \
                     patch.object(runner, 'revision', return_value='fixture-code'), \
                     patch.object(runner, 'summary', return_value={'A': {'primary_eligible': True}, 'B': {'primary_eligible': True}}), \
                     patch('ptdialect.reporting.report'):
                    frozen = runner.freeze_selection('fixture-unused')
                self.assertEqual(frozen['finalists'], ['D11'])
                self.assertEqual(frozen['selection_run_ids'], ['medium'])
                self.assertEqual(frozen['selected_feature_model_overrides']['D11'], {'whisper': 'openai/whisper-medium'})
                self.assertEqual(frozen['selected_feature_revisions']['D11'], {'openai/whisper-medium': 'a' * 40})
                self.assertEqual(frozen['selected_feature_override_helper_sha256']['D11'], 'fixture-helper')
                self.assertEqual(frozen['near_tie_estimated_frontend_plus_classifier_rtf'], {})
            finally:
                os.chdir(prior)


if __name__ == '__main__':
    unittest.main()
