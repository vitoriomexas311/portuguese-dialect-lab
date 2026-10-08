"""Allocated controller checks use synthetic results, no model or corpus access."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest

from huggingface_hub import HfApi
from ptdialect import features
from ptdialect.active import STRATEGIES
from ptdialect.active_d27_study import PINS, FEATURE_SHA, pinned_cached_condition, validate_results


class ActiveStudyControls(unittest.TestCase):
    def test_pinned_scope_forbids_latest_resolution_and_restores_on_failure(self):
        before, seconds = dict(features.MODEL_REVISIONS), features.MAX_SECONDS
        with self.assertRaisesRegex(RuntimeError, 'fixture'):
            with pinned_cached_condition():
                self.assertEqual(features.MODEL_REVISIONS, PINS)
                self.assertEqual(features.MAX_SECONDS, 10)
                with self.assertRaisesRegex(AssertionError, 'Latest-revision'):
                    HfApi().model_info('must-not-resolve')
                raise RuntimeError('fixture')
        self.assertEqual(features.MODEL_REVISIONS, before)
        self.assertEqual(features.MAX_SECONDS, seconds)

    def test_actual_validation_requires_same_initial_groups_ids_and_zero_computation(self):
        expected = dict(benchmark_identity='synthetic-cohort', labels=['A','B'],
            training_candidate_digest='train', evaluation_digest='eval', pool_seconds=123., candidate_clips=8, evaluation_clips=4)
        audit = dict(forbidden_calls={}, read_only_lock_bypasses=3,
            feature_events=[dict(computed=0, cache_hits=12) for _ in range(3)],
            feature_identities=[dict(model_id=model, revision=pin, implementation_sha256=FEATURE_SHA) for model,pin in PINS.items()])
        prior = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                root = Path('new'); root.mkdir()
                old = Path('results/active') / (expected['benchmark_identity'][:12] + '-whisper'); old.mkdir(parents=True)
                paths=[]
                for strategy in STRATEGIES:
                    for seed in (17,42,73):
                        row = dict(expected, status='completed', detector_method='D27', strategy=strategy, seed=seed,
                                   initial_seed_digest=str(seed), feature_audit=audit, rounds=[{}]*5)
                        path=root/f'{strategy}-{seed}.json';path.write_text(json.dumps(row));paths.append(path)
                        (old/path.name).write_text(json.dumps(row))
                self.assertEqual(len(validate_results(paths,expected)),18)
                altered=copy.deepcopy(row);altered['feature_audit']['feature_events'][0]['computed']=1
                path.write_text(json.dumps(altered))
                with self.assertRaisesRegex(ValueError,'cache hit'):
                    validate_results(paths,expected)
                altered=copy.deepcopy(row);altered['initial_seed_digest']='different'
                path.write_text(json.dumps(altered))
                with self.assertRaisesRegex(ValueError,'Legacy'):
                    validate_results(paths,expected)
            finally:os.chdir(prior)


if __name__=='__main__':unittest.main()
