"""Meaningful checks against leakage and invalid experiment evidence."""
import unittest

import numpy as np

from ptdialect.benchmark import DataError, benchmark_identity, connected_groups, validate_isolation
from ptdialect.metrics import bootstrap_f1, detection_metrics
from ptdialect.runner import inference_records, labeled_pool_split


class ResearchInvariants(unittest.TestCase):
    def test_task_identity_ignores_paths_hypotheses_but_detects_truth_changes(self):
        original = dict(id="x", label="A", speaker_id="s", text="gold", path="/old")
        moved = dict(original, path="/new", asr_text="machine hypothesis")
        self.assertEqual(benchmark_identity([original]), benchmark_identity([moved]))
        self.assertNotEqual(benchmark_identity([original]), benchmark_identity([dict(moved, label="B")]))

    def test_hidden_label_pool_has_no_labeled_speaker(self):
        rows = [dict(id=f"{c}-{s}-{i}", label=c, speaker_id=f"{c}-{s}")
                for c in ("A", "B") for s in range(10) for i in range(3)]
        labeled, pool = labeled_pool_split(rows)
        self.assertFalse({r["speaker_id"] for r in labeled} & {r["speaker_id"] for r in pool})
        self.assertEqual(len(labeled) + len(pool), len(rows))

    def test_transitive_recording_speaker_group_isolation(self):
        rows = [dict(id="a", speaker_id="s1", recording_id="r1", split="train"),
                dict(id="b", speaker_id="s2", recording_id="r1", split="train"),
                dict(id="c", speaker_id="s2", recording_id="r2", split="test")]
        self.assertEqual(len(connected_groups(rows)), 1)
        with self.assertRaises(DataError):
            validate_isolation(rows)

    def test_duplicate_audio_crossing_split_rejected(self):
        rows = [dict(id="a", speaker_id="s1", recording_id="r1", audio_sha256="same", split="train"),
                dict(id="b", speaker_id="s2", recording_id="r2", audio_sha256="same", split="dev")]
        with self.assertRaises(DataError):
            validate_isolation(rows)

    def test_reference_and_geography_cannot_enter_features(self):
        row = dict(id="x", path="x.wav", duration=10, label="pt-BR", text="reference", english="gold", source="BR", asr_text="hypothesis")
        self.assertEqual(inference_records([row])[0], dict(id="x", path="x.wav", duration=10, asr_text="hypothesis"))

    def test_speaker_weighting_prevents_clip_count_dominance(self):
        y = [0] * 10 + [1]
        p = np.array([[.9, .1]] * 11)
        metrics = detection_metrics(y, p, ["many"] * 10 + ["one"], ["A", "B"])
        self.assertAlmostEqual(metrics["accuracy"], .5)
        self.assertAlmostEqual(metrics["balanced_accuracy"], .5)
        self.assertAlmostEqual(metrics["speaker_balanced_macro_f1"], 1 / 3)

    def test_invalid_probabilities_fail(self):
        with self.assertRaises(ValueError):
            detection_metrics([0], [[2, 1]], ["s"], ["A", "B"])

    def test_perfect_predictions_have_perfect_bootstrap_interval(self):
        interval = bootstrap_f1([0, 0, 1, 1], np.array([[1, 0], [1, 0], [0, 1], [0, 1]]), ["a", "b", "c", "d"], ["A", "B"], n=20)
        self.assertEqual((interval["low"], interval["high"]), (1, 1))


if __name__ == "__main__":
    unittest.main()
