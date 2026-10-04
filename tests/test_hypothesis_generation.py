"""No neural models: reference blindness, cache identity, and screening boundaries."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from ptdialect import phones

REVISION = "a" * 40


def fake_audio(record):
    return np.zeros(16000, dtype=np.float32)


class FakeASR:
    opened = 0
    closed = 0
    decoded = 0

    def __init__(self, name, *, device, revision):
        type(self).opened += 1
        self.identity = dict(model_id=phones.ASR_MODELS[name], revision=revision,
                             asr_name=name, task="transcribe")
        self.load_seconds = 0.1

    def transcribe(self, audio):
        assert isinstance(audio, np.ndarray) and audio.shape == (16000,)
        type(self).decoded += 1
        return ""  # Genuine CTC/ASR silence is retained, not fabricated text.

    def close(self):
        type(self).closed += 1


class GenerationControls(unittest.TestCase):
    def setUp(self):
        FakeASR.opened = FakeASR.closed = FakeASR.decoded = 0
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        audio = self.root / "clip.wav"
        audio.write_bytes(b"mock audio bytes")
        self.row = dict(id="one", path=str(audio), duration=1, split="train",
                        audio_sha256=hashlib.sha256(audio.read_bytes()).hexdigest(),
                        label="secret-label", text="SECRET GOLD TRANSCRIPT")
        self.stack = [patch.object(phones, "ASRAdapter", FakeASR),
                      patch.object(phones, "_audio", fake_audio),
                      patch.object(phones, "_model_identity", lambda model_id, revision: dict(model_id=model_id, revision=revision))]
        for p in self.stack:
            p.start()
            self.addCleanup(p.stop)

    def annotate(self, rows, name, revision=REVISION):
        return phones.annotate_audio_hypotheses(rows, self.root / name, kind="asr_text",
                 revision=revision, cache_dir=self.root / "shared-cache", screening_only=True)

    def test_shared_cache_ignores_labels_and_references_and_preserves_empty(self):
        a = self.annotate([self.row], "first")
        b = self.annotate([dict(self.row, label="different", text="OTHER GOLD", id="other")], "second")
        self.assertEqual((a["empty_machine_hypotheses"], b["empty_machine_hypotheses"]), (1, 1))
        self.assertEqual(b["cache_hits"], 1)
        self.assertEqual((FakeASR.opened, FakeASR.closed, FakeASR.decoded), (1, 1, 1))
        cache = next((self.root / "shared-cache").glob("*.json")).read_text()
        self.assertNotIn("GOLD", cache)
        self.assertNotIn("secret-label", cache)
        saved = json.loads(Path(b["output"]).read_text())
        self.assertEqual((saved["asr_text"], saved["text"]), ("", "OTHER GOLD"))

    def test_revision_and_segment_bounds_cannot_reuse_predictions(self):
        self.annotate([self.row], "first")
        b = self.annotate([dict(self.row, start=0.5)], "segment")
        c = self.annotate([self.row], "revision", revision="b" * 40)
        self.assertEqual((b["cache_hits"], c["cache_hits"], FakeASR.decoded), (0, 0, 3))
        self.assertEqual(FakeASR.opened, FakeASR.closed)

    def test_mutable_revision_sealed_test_and_bad_audio_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "immutable"):
            self.annotate([self.row], "bad-revision", revision="main")
        with self.assertRaisesRegex(ValueError, "sealed"):
            self.annotate([dict(self.row, split="test")], "test")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.annotate([dict(self.row, audio_sha256="wrong")], "checksum")
        self.assertEqual(FakeASR.opened, 0)

    def test_tampered_shared_cache_is_rejected_before_model_load(self):
        self.annotate([self.row], "first")
        cache = next((self.root / "shared-cache").glob("*.json"))
        entry = json.loads(cache.read_text())
        entry["identity"]["revision"] = "b" * 40
        cache.write_text(json.dumps(entry))
        with self.assertRaisesRegex(ValueError, "Invalid hypothesis cache"):
            self.annotate([self.row], "second")
        self.assertEqual(FakeASR.opened, 1)


if __name__ == "__main__":
    unittest.main()
