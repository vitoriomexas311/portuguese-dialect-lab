"""Saved evidence must not compare different cohorts or count variants twice."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from ptdialect.cohort_reporting import best_per_method, cost_for_run, group_validation, report_all, score


def run(run_id="base", method="D09", value=.6, **changes):
    row = {"run_id": run_id, "method_id": method, "method_name": "fixture method", "status": "completed",
           "evaluation_split": "dev", "labels": ["pt-BR", "pt-PT"], "evaluation_digest": "eval-a", "training_digest": "train-a",
           "condition_seconds": 10, "labeled_fraction": .8, "seed": 42, "benchmark_track": "primary",
           "feature": "wavlm", "training_speakers": 6, "estimator_parameters": {},
           "metrics": {"speaker_balanced_macro_f1": value, "speakers": 4, "clips": 8,
                       "per_class_recall": {"pt-BR": .7, "pt-PT": .5},
                       "accuracy_coverage": [{"coverage": 1., "accuracy": value}, {"coverage": .5, "accuracy": .9}]}}
    row.update(changes)
    return row


class CohortReportingTests(unittest.TestCase):
    def test_exact_id_label_seed_condition_and_track_separation(self):
        rows = [run(), run("eval-b", evaluation_digest="eval-b"), run("train-b", training_digest="train-b"),
                run("other-labels", labels=["same-count-a", "same-count-b"]), run("seed", seed=73),
                run("duration", condition_seconds=3), run("fraction", labeled_fraction=.5),
                run("track", benchmark_track="exploratory")]
        groups, missing = group_validation(rows)
        self.assertEqual(len(groups), 8)
        self.assertFalse(missing)

    def test_conflicting_portable_dataset_identities_do_not_mix(self):
        groups, _ = group_validation([run("data-a", benchmark_identity="CV17"), run("data-b", benchmark_identity="CV22")])
        self.assertEqual(len(groups), 2)

    def test_failed_metrics_are_not_scores_and_variants_not_new_methods(self):
        base = run(value=.6)
        tuned = run("C-variant", value=.7, estimator_parameters={"C": .01})
        failed = run("failed", value=.99, status="failed")
        self.assertIsNone(score(failed))
        self.assertIsNone(score(run("failed-null", status="failed", metrics=None)))
        chosen = best_per_method([base, tuned, failed])
        self.assertEqual(len(chosen), 1)
        self.assertEqual(chosen[0]["run_id"], "C-variant")
        checkpoint = run("medium-checkpoint", method="D09", value=.8,
                         feature_model_overrides={"whisper": "openai/whisper-medium"})
        chosen = best_per_method([base, tuned, checkpoint, failed])
        self.assertEqual(len(chosen), 1)
        self.assertEqual(chosen[0]["run_id"], "medium-checkpoint")

    def test_source_tables_keep_attempts_and_test_does_not_select(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "experiments/D09"; folder.mkdir(parents=True)
            rows = [run(), run("tuned", value=.7, estimator_parameters={"C": .01}),
                    run("failed", value=.99, status="failed"), run("test", value=.999, evaluation_split="test")]
            for row in rows:
                (folder / f"{row['run_id']}.json").write_text(json.dumps(row))
            summary = report_all(root, make_figures=False)
            self.assertEqual(summary["test_records_separate"], 1)
            self.assertEqual(summary["cohorts"][0]["measured_methods"], 1)
            cohort = next((root / "cohorts").iterdir())
            source = json.loads((cohort / "source-table.json").read_text())
            self.assertEqual(source["selected_run_ids"], ["tuned"])
            self.assertEqual(len(source["all_runs"]), 3)
            with (cohort / "source-table.csv").open() as stream:
                csv_rows = list(csv.DictReader(stream))
            failed = next(row for row in csv_rows if row["run_id"] == "failed")
            self.assertEqual(failed["macro_f1"], "")
            self.assertIn("Frozen-test evidence kept separate", (root / "COHORTS.md").read_text())

    def test_cost_requires_matching_identity_and_never_zero_for_unknown(self):
        identity = {"feature": "wavlm", "device": "cpu", "max_seconds": 10, "revision": "a"}
        table = {"maximum_audio_seconds_condition": 10, "features": {"wavlm": {
            "estimated_rtf": .04, "identity": identity, "event_line": 1, "event_digest": "event", "computed_rows": 200}}}
        row = run(feature_identities=[identity], evaluation_audio_seconds=10, predict_seconds=.1)
        self.assertAlmostEqual(cost_for_run(row, table)["estimated_compute_rtf"], .05)
        row["feature_identities"] = [{**identity, "revision": "different"}]
        self.assertFalse(cost_for_run(row, table)["known"])
        self.assertIsNone(cost_for_run(run(feature="acoustic_text"), table)["estimated_compute_rtf"])

    def test_combined_figure_pair_is_generated_from_fixture(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); folder = root / "experiments/D09"; folder.mkdir(parents=True)
            (folder / "fixture.json").write_text(json.dumps(run()))
            report_all(root, make_figures=True)
            cohort = next((root / "cohorts").iterdir())
            self.assertGreater((cohort / "comparison.png").stat().st_size, 1000)
            self.assertIn("Saved validation cohort", (cohort / "comparison.svg").read_text())


if __name__ == "__main__":
    unittest.main()
