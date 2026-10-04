"""Variable evidence aggregation is paired and never a fixed-duration score."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from ptdialect.aggregation_analysis import analyze_run, analyze_runs, paired_bootstrap, parse_predictions


def fixture():
    return dict(run_id="fixture-dev", method_id="D27", status="completed", evaluation_split="dev", labels=["a", "b"],
                evaluation_digest="eval", training_digest="train", condition_seconds=10, labeled_fraction=.8, seed=42, benchmark_track="exploratory",
                predictions=[dict(id_hash=str(i), speaker_hash="speaker-a" if i < 3 else "speaker-b", reference="a" if i < 3 else "b", probabilities=p)
                             for i, p in enumerate([[.49, .51], [.49, .51], [.99, .01], [.1, .9]])])


class AggregationTests(unittest.TestCase):
    def test_mean_probability_changes_output_unit_and_records_variable_budget(self):
        result = analyze_run(fixture(), n=10)
        self.assertEqual(result["all_read_clips_mean_probability_macro_f1"], 1)
        self.assertLess(result["utterance_speaker_weighted_macro_f1"], 1)
        self.assertEqual(result["clips_per_group_min"], 1)
        self.assertEqual(result["clips_per_group_max"], 3)
        self.assertEqual(result["new_method_count"], 0)
        self.assertIn("not recorded", result["actual_per_group_audio_duration"])

    def test_test_phase_failed_runs_and_mixed_group_truth_are_rejected(self):
        for change in ({"evaluation_split": "test"}, {"status": "failed"}):
            row = fixture(); row.update(change)
            with self.assertRaises(ValueError): parse_predictions(row)
        row = fixture(); row["predictions"][0]["reference"] = "b"
        with self.assertRaisesRegex(ValueError, "constant"):
            parse_predictions(row)

    def test_repeated_bootstrap_groups_get_new_identifiers(self):
        y = np.array([0, 0, 1, 1]); speakers = np.array(["a", "b", "c", "d"])
        p = np.array([[.8, .2], [.4, .6], [.2, .8], [.7, .3]])
        class RepeatedSampler:
            def choice(self, indices, size, replace=True): return np.repeat(indices[0], size)
        from ptdialect import aggregation_analysis as module
        original = module._f1; observed = []
        def capture(target, probability, groups, k):
            observed.append(list(groups)); return original(target, probability, groups, k)
        with patch.object(module.np.random, "default_rng", return_value=RepeatedSampler()), patch.object(module, "_f1", side_effect=capture):
            result = paired_bootstrap(y, p, speakers, n=1)
        self.assertEqual(len(set(observed[0])), 4)
        self.assertTrue(result["repeated_group_copies_have_distinct_bootstrap_IDs"])

    def test_different_cohort_or_clip_pairing_is_not_combined(self):
        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory) / "a.json", Path(directory) / "b.json"
            a.write_text(json.dumps(fixture()))
            other = fixture(); other["evaluation_digest"] = "different"
            other["method_id"] = "D11"
            b.write_text(json.dumps(other))
            with self.assertRaisesRegex(ValueError, "different saved validation cohorts"):
                analyze_runs([a, b], directory, n=1)
            other = fixture(); other["method_id"] = "D11"; other["predictions"][0]["id_hash"] = "different-clip"
            b.write_text(json.dumps(other))
            with self.assertRaisesRegex(ValueError, "pairing differs"):
                analyze_runs([a, b], directory, n=1)


if __name__ == "__main__": unittest.main()
