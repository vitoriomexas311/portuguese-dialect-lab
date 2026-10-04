"""Interrupted queues must neither duplicate completed work nor rewrite old evidence."""
import json
from pathlib import Path
import tempfile
import unittest

from ptdialect.campaign import finish_interrupted, matching_completed
from ptdialect.benchmark import balanced_subset, benchmark_identity
from ptdialect.io import digest, write_json, write_jsonl
from ptdialect.runner import labeled_pool_split


class CampaignResumeTests(unittest.TestCase):
    def test_resume_requires_same_manifest_cohort_recipe_and_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{"id": f"{label}-{i}", "label": label, "speaker_id": f"{label}-{i}",
                     "recording_id": f"{label}-{i}", "duration": 10, "dataset": "fixture",
                     "label_provenance": "reviewed fixture", "split": split}
                    for label in ("a", "b") for i, split in enumerate(["train"]*3 + ["dev"]*2 + ["test"]*2)]
            manifest = root / "manifest.jsonl"; write_jsonl(manifest, rows)
            train = balanced_subset([r for r in rows if r["split"] == "train"], 150)
            train, _ = labeled_pool_split(train, .8, 42)
            dev = balanced_subset([r for r in rows if r["split"] == "dev"], 50)
            row = {"status": "completed", "method_id": "D11", "seed": 42,
                   "evaluation_split": "dev", "condition_seconds": 10, "labeled_fraction": .8,
                   "estimator_parameters": {}, "labels": ["a", "b"], "benchmark_track": "exploratory",
                   "manifest_digest": digest(rows), "benchmark_identity": benchmark_identity(rows),
                   "training_digest": digest([r["id"] for r in train]),
                   "evaluation_digest": digest([r["id"] for r in dev])}
            path = root / "experiments/D11/run.json"; write_json(path, row)
            kwargs = dict(train_limit=150, eval_limit=50, seed=42, allow_exploratory=True,
                          output_root=root / "experiments")
            self.assertEqual(matching_completed(manifest, "D11", **kwargs), str(path))
            for key, changed in [("status", "failed"), ("seed", 17), ("estimator_parameters", {"C": .1}),
                                 ("evaluation_digest", "different"), ("manifest_digest", "different")]:
                write_json(path, dict(row, **{key: changed}))
                self.assertIsNone(matching_completed(manifest, "D11", **kwargs), key)

    def test_only_owned_running_artifact_gets_failure_status(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            running, completed, unrelated = [root / name for name in ("new.json", "completed.json", "old.json")]
            write_json(running, {"status": "running"})
            write_json(completed, {"status": "completed", "metrics": {"score": .5}})
            write_json(unrelated, {"status": "running"})
            finish_interrupted([running, completed], "failed", "child terminated by signal")
            self.assertEqual(json.loads(running.read_text())["status"], "failed")
            self.assertEqual(json.loads(completed.read_text())["status"], "completed")
            self.assertEqual(json.loads(unrelated.read_text())["status"], "running")


if __name__ == "__main__":
    unittest.main()
