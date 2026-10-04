"""Frozen tests require committed policy and cannot manufacture duration evidence."""
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from ptdialect.benchmark import benchmark_identity
from ptdialect.finalist_campaign import committed_selection, completed_match, run
from ptdialect.io import write_json, write_jsonl


@contextmanager
def repository():
    with tempfile.TemporaryDirectory() as directory:
        prior = Path.cwd(); os.chdir(directory)
        try:
            subprocess.run(["git", "init", "-q"], check=True)
            yield Path(directory)
        finally:
            os.chdir(prior)


def commit_selection(selection):
    write_json("results/freeze.json", selection)
    subprocess.run(["git", "add", "results/freeze.json"], check=True)
    subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                    "commit", "-qm", "freeze fixture"], check=True)


class FinalistCampaignTests(unittest.TestCase):
    def test_policy_must_equal_committed_file(self):
        with repository():
            selection = {"finalists": ["D11"], "test_recipe": {"seeds": [42]}}
            commit_selection(selection)
            actual, sha = committed_selection("results/freeze.json")
            self.assertEqual(actual, selection)
            self.assertEqual(len(sha), 64)
            write_json("results/freeze.json", dict(selection, finalists=["D02"]))
            with self.assertRaises(ValueError):
                committed_selection("results/freeze.json")

    def test_resume_requires_same_full_selection_and_actual_success(self):
        with repository():
            selection = {"finalists": ["D11"], "test_recipe": {"seeds": [42]}}
            row = dict(status="completed", evaluation_split="test", seed=42,
                       condition_seconds=10, selection_freeze=selection)
            path = "results/experiments/D11/run.json"; write_json(path, row)
            self.assertEqual(completed_match(selection, "D11", 42, 10), path)
            self.assertIsNone(completed_match(selection, "D11", 17, 10))
            self.assertIsNone(completed_match(dict(selection, finalists=["D11", "D02"]), "D11", 42, 10))
            write_json(path, dict(row, status="failed"))
            self.assertIsNone(completed_match(selection, "D11", 42, 10))

    def test_no_natural_thirty_second_clip_means_no_model_job(self):
        with repository():
            rows = [dict(id="x", label="A", speaker_id="s", recording_id="s", split="test", duration=8)]
            write_jsonl("manifest.jsonl", rows)
            selection = {"benchmark_identity": benchmark_identity(rows), "finalists": ["D11"],
                         "test_recipe": {"seeds": [42], "duration_seconds": [30]}}
            commit_selection(selection)
            with patch("ptdialect.finalist_campaign.subprocess.Popen", side_effect=AssertionError("No model may run")):
                # committed_selection's git read uses Popen internally; resolve it before guarding jobs.
                with patch("ptdialect.finalist_campaign.committed_selection", return_value=(selection, "sha")):
                    state = run("manifest.jsonl", "results/freeze.json", durations=[30], commit=False)
            self.assertEqual(state["jobs"], [])
            self.assertEqual(state["unavailable_conditions"][0]["maximum_test_clip_seconds"], 8)


if __name__ == "__main__":
    unittest.main()
