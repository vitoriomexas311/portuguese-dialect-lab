"""Genuine audio-derived phone/ASR hypothesis generation; no reference G2P.

All hypothesis manifests and caches are local artifacts, not ground truth.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
import numpy as np

from .downstream import ASRAdapter, _model_identity, _dispose
from .features import MAX_SECONDS, SAMPLE_RATE, _audio

PHONE_MODEL = "facebook/wav2vec2-lv-60-espeak-cv-ft"


class PhoneAdapter:
    """Audio CTC phone recognition, never transcript-to-phone conversion.

    The checkpoint is multilingual, not a validated Portuguese-dialect phone
    oracle. Decoding disables tokenizer G2P and requires no reference text.
    """
    def __init__(self, *, device: str = "cpu", revision: str | None = None):
        import torch
        from transformers import AutoFeatureExtractor, AutoModelForCTC, Wav2Vec2PhonemeCTCTokenizer
        self.identity = _model_identity(PHONE_MODEL, revision)
        self.device, self.torch = device, torch
        model_id, revision = self.identity["model_id"], self.identity["revision"]
        started = time.monotonic()
        self.extractor = AutoFeatureExtractor.from_pretrained(model_id, revision=revision)
        self.tokenizer = Wav2Vec2PhonemeCTCTokenizer.from_pretrained(model_id, revision=revision, do_phonemize=False)
        self.model = AutoModelForCTC.from_pretrained(model_id, revision=revision).to(device).eval()
        self.load_seconds = time.monotonic() - started

    def recognize(self, audio: np.ndarray) -> str:
        inputs = self.extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        with self.torch.inference_mode():
            logits = self.model(**{k: v.to(self.device) for k, v in inputs.items()}).logits
        return self.tokenizer.batch_decode(logits.argmax(dim=-1), skip_special_tokens=True)[0].strip()

    def close(self):
        del self.model
        _dispose()


def annotate_audio_hypotheses(records: list[dict], out_dir: str | Path, *, kind: str = "phones",
                              asr_name: str = "whisper-small", device: str = "cpu") -> dict:
    """Create a local augmented manifest containing genuine machine hypotheses.

    The output intentionally preserves references for later evaluation; keep it
    local. References/labels are never passed to a speech decoder or cache key.
    """
    if kind not in {"phones", "asr_text"}:
        raise ValueError("kind must be phones or asr_text")
    if not records:
        raise ValueError("No audio records for hypothesis generation")
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "manifest.hypotheses.jsonl"
    if destination.exists():
        raise FileExistsError("Use a fresh hypothesis run directory")
    adapter = PhoneAdapter(device=device) if kind == "phones" else ASRAdapter(asr_name, device=device)
    identity = dict(adapter.identity, kind=kind, sample_rate=SAMPLE_RATE, max_seconds=MAX_SECONDS,
                    device=device, dtype="float32", decoding="greedy_ctc" if kind == "phones" else "greedy_whisper",
                    implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    cache = output / "hypothesis-cache"
    cache.mkdir(exist_ok=True)
    completed = 0
    hits = 0
    elapsed_inference = 0.0
    try:
        with destination.open("x") as stream:
            for record in records:
                digest = hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest()
                config = dict(identity, audio_sha256=digest, start=record.get("start", 0), end=record.get("end"))
                key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
                cached = cache / f"{key}.json"
                if cached.exists():
                    prediction = json.loads(cached.read_text())["hypothesis"]
                    hits += 1
                else:
                    audio = _audio(record)
                    started = time.monotonic()
                    prediction = adapter.recognize(audio) if kind == "phones" else adapter.transcribe(audio)
                    elapsed_inference += time.monotonic() - started
                    cached.write_text(json.dumps({"identity": config, "hypothesis": prediction}, ensure_ascii=False) + "\n")
                enriched = dict(record)
                enriched[kind] = prediction
                enriched[kind + "_provenance"] = identity
                stream.write(json.dumps(enriched, ensure_ascii=False) + "\n")
                stream.flush()
                completed += 1
    finally:
        adapter.close()
    report = {"status": "completed", "kind": kind, "n": completed, "cache_hits": hits,
              "model": identity, "inference_seconds": elapsed_inference,
              "interpretation": "machine predictions, not human phonetic/transcript ground truth",
              "output": str(destination)}
    (output / "hypotheses-report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


