"""Active acquisition isolation and confound diagnostic control invariants."""
import tempfile
import unittest
import json
from pathlib import Path
import numpy as np
import soundfile as sf

from ptdialect.active import _duration_batch, _score_order
from ptdialect.controls import baseline_probabilities, matched_cohort, metadata_features, reference_overlap
from ptdialect.benchmark import DataError, benchmark_identity
from ptdialect.runner import inference_records


class RestrictedMetadata(dict):
    """Fail if acquisition/extraction tries to inspect a forbidden field."""
    def __getitem__(self, key):
        allowed = {"speaker_id", "duration"} if "speaker_id" in self.keys() else {"path"}
        if key not in allowed:
            raise AssertionError(f"Forbidden metadata access: {key}")
        return super().__getitem__(key)


class ActiveIsolationTests(unittest.TestCase):
    def setUp(self):
        self.metadata = [RestrictedMetadata(speaker_id=s, duration=d) for s, d in
                         [("a", 4), ("a", 5), ("b", 6), ("c", 7)]]

    def test_query_reveals_complete_speaker_and_charges_all_clips_once(self):
        chosen = _duration_batch(np.array([0, 2, 3, 1]), np.arange(4), self.metadata, 15)
        self.assertEqual(set(chosen), {0, 1, 2})
        self.assertEqual(len(chosen), len(set(chosen)))
        self.assertEqual(sum(self.metadata[i]["duration"] for i in chosen), 15)
        for speaker in {self.metadata[i]["speaker_id"] for i in chosen}:
            all_indices = {i for i, r in enumerate(self.metadata) if r["speaker_id"] == speaker}
            self.assertTrue(all_indices.issubset(chosen))

    def test_query_skips_oversized_speaker_instead_of_buying_partial_label(self):
        chosen = _duration_batch(np.arange(4), np.arange(4), self.metadata, 8)
        self.assertEqual(chosen, [2])
        self.assertNotIn(0, chosen)
        self.assertNotIn(1, chosen)

    def test_empty_or_exhausted_budget_reveals_nothing(self):
        self.assertEqual(_duration_batch(np.arange(4), np.arange(4), self.metadata, 0), [])
        self.assertEqual(_duration_batch(np.array([], dtype=int), np.array([], dtype=int), self.metadata, 10), [])

    def test_selection_uses_revealed_labels_only_and_returns_pool_order(self):
        X = np.array([[0., 0], [1, 1], [0, 1], [2, 1], [1, 0], [2, 2]])
        labeled, pool = [0, 1, 2], np.array([3, 4, 5])
        # Only these revealed labels are supplied. No records, hidden oracle,
        # reference transcript or dev label reaches any acquisition strategy.
        revealed = np.array([0, 1, 0])
        probability = np.array([[.5, .5], [.9, .1], [.6, .4]])
        for strategy in ("random", "entropy", "margin", "coreset", "committee", "badge"):
            with self.subTest(strategy=strategy):
                order = _score_order(strategy, X, labeled, pool, revealed, probability,
                                     np.random.default_rng(17), 17)
                self.assertEqual(set(order), {0, 1, 2})
                self.assertEqual(len(order), 3)

    def test_inference_sanitizer_removes_labels_references_and_identity(self):
        row = dict(id="clip", path="a.wav", duration=5, asr_text="hypothesis", phones="a ɾ",
                   label="pt-BR", text="reference", english="translation", speaker_id="speaker",
                   country="BR", source="source", dataset="corpus")
        sanitized = inference_records([row])[0]
        self.assertEqual(set(sanitized), {"id", "path", "duration", "asr_text", "phones"})


class ConfoundControlTests(unittest.TestCase):
    def test_exploratory_labels_require_opt_in_and_keep_frozen_groups(self):
        rows = []
        for label in ("region_a", "region_b"):
            for split, count in (("train", 3), ("dev", 2), ("test", 1)):
                for number in range(count):
                    key = f"{label}:{split}:{number}"
                    rows.append(dict(id=key, dataset="fixture", source="fixture", path="unopened.wav",
                                     speaker_id=key, recording_id=key, label=label, duration=4,
                                     label_level="region", label_provenance="self_report", split=split,
                                     text="sealed reference" if split == "test" else "fixture prompt"))
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "fixture.jsonl"
            manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
            evidence = Path(directory) / "evidence.json"
            evidence.write_text(json.dumps({"labels": {label: {"primary_eligible": False}
                                                       for label in ("region_a", "region_b")}}))
            with self.assertRaises(DataError):
                matched_cohort(manifest, evidence)
            labels, train, pool, dev, _, identity = matched_cohort(
                manifest, Path(directory) / "no_primary_evidence_needed.json", allow_exploratory=True)
        self.assertEqual(labels, ["region_a", "region_b"])
        self.assertEqual(identity, benchmark_identity(rows))
        self.assertEqual(len(train) + len(pool), 6)
        self.assertEqual(len(dev), 4)
        self.assertTrue(all(row["split"] == "train" for row in train + pool))
        self.assertTrue(all(row["split"] == "dev" for row in dev))
        self.assertFalse({row["speaker_id"] for row in train} & {row["speaker_id"] for row in pool})

    def test_prior_counts_each_speaker_once_and_random_seed_is_reproducible(self):
        first, prior = baseline_probabilities([0, 0, 0, 1], ["a", "a", "a", "b"], 2, 20, 42)
        second, _ = baseline_probabilities([0, 1], ["a", "b"], 2, 20, 42)
        np.testing.assert_allclose(prior, [.5, .5])
        np.testing.assert_array_equal(first["stratified_random"], second["stratified_random"])
        for matrix in first.values():
            np.testing.assert_allclose(matrix.sum(axis=1), 1)

    def test_prompt_overlap_reports_counts_without_emitting_reference_strings(self):
        result = reference_overlap([{"text": "  Olá MUNDO "}], [{"text": "olá mundo"}, {"text": "outra frase"}])
        self.assertEqual(result["dev_clips_with_exact_train_prompt"], 1)
        self.assertEqual(result["dev_exact_prompt_overlap_fraction"], .5)
        self.assertNotIn("olá mundo", str(result))

    def test_metadata_features_read_only_path_and_cannot_use_label_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.wav"
            sf.write(path, np.column_stack([np.zeros(1000), np.ones(1000) * .1]), 20000, subtype="PCM_16")
            row = RestrictedMetadata(path=str(path))
            table = metadata_features([row], include_signal=True)
        self.assertEqual(table.loc[0, "channels"], 2)
        self.assertEqual(table.loc[0, "sample_rate"], 20000)
        self.assertAlmostEqual(table.loc[0, "duration_seconds"], .05)
        self.assertNotIn("path", table.columns)
        self.assertNotIn("label", table.columns)
        self.assertNotIn("speaker_id", table.columns)
        self.assertTrue(np.isfinite(table.select_dtypes(include="number").to_numpy()).all())


if __name__ == "__main__":
    unittest.main()
