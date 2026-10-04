"""Genuine audio-derived phone/ASR hypothesis generation; no reference G2P.

All hypothesis manifests and caches are local artifacts, not ground truth.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
import re
import time
from pathlib import Path
import numpy as np

from .downstream import ASRAdapter, ASR_MODELS, _model_identity, _dispose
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
                              asr_name: str = "whisper-small", device: str = "cpu", resume: bool = False,
                              revision: str | None = None, cache_dir: str | Path | None = None,
                              screening_only: bool = False) -> dict:
    """Create a local augmented manifest containing genuine machine hypotheses.

    The output intentionally preserves references for later evaluation; keep it
    local. References/labels are never passed to a speech decoder or cache key.
    """
    if kind not in {"phones", "asr_text"}:
        raise ValueError("kind must be phones or asr_text")
    if not records:
        raise ValueError("No audio records for hypothesis generation")
    if revision is not None and not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Generator revision must be an immutable full 40-character commit SHA")
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("Duplicate hypothesis request IDs")
    if screening_only and any(r.get("split") not in {"train", "dev"} for r in records):
        raise ValueError("Screening jobs accept train/dev requests only; sealed test decoding is forbidden")
    if kind == "asr_text" and asr_name not in ASR_MODELS:
        raise ValueError(f"Unknown ASR: {asr_name}")
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "manifest.hypotheses.jsonl"
    if destination.exists() and not resume:
        raise FileExistsError("Use a fresh hypothesis run directory or explicitly --resume from matching content-addressed caches")
    model_id = PHONE_MODEL if kind == "phones" else ASR_MODELS[asr_name]
    model_identity = _model_identity(model_id, revision)
    if revision is not None and model_identity["revision"] != revision:
        raise ValueError("Resolved generator revision differs from the requested immutable revision")
    if kind == "asr_text":
        model_identity.update(asr_name=asr_name, task="transcribe")
    identity = dict(model_identity, kind=kind, sample_rate=SAMPLE_RATE, max_seconds=MAX_SECONDS,
                    device=device, dtype="float32", decoding="greedy_ctc" if kind == "phones" else "greedy_whisper",
                    implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    audio_implementation_sha256=hashlib.sha256(inspect.getsource(_audio).encode()).hexdigest(),
                    decoder_implementation_sha256=hashlib.sha256(inspect.getsource(PhoneAdapter if kind == "phones" else ASRAdapter).encode()).hexdigest(),
                    decoding_config=({"do_phonemize": False, "ctc": "argmax_then_collapse"} if kind == "phones" else
                                     {"language": "portuguese", "task": "transcribe", "do_sample": False,
                                      "max_new_tokens": 256, "beam_size": 1, "prompt": None}),
                    versions={p: importlib.metadata.version(p) for p in ("numpy", "torch", "transformers", "librosa", "soundfile")})
    cache = Path(cache_dir) if cache_dir is not None else output / "hypothesis-cache"
    cache.mkdir(parents=True, exist_ok=True)
    adapter = None  # All-cache jobs resolve identity but never load neural weights.
    completed = 0
    hits = 0
    elapsed_inference = 0.0
    empty = 0
    load_seconds = 0.0
    started_job = time.monotonic()
    try:
        temporary = destination.with_suffix(".jsonl.partial")
        with temporary.open("w") as stream:
            for record in records:
                digest = hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest()
                if record.get("audio_sha256") not in (None, digest):
                    raise ValueError("Request audio checksum differs from the file being decoded")
                config = dict(identity, audio_sha256=digest, start=record.get("start", 0), end=record.get("end"))
                key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
                cached = cache / f"{key}.json"
                if cached.exists():
                    entry = json.loads(cached.read_text())
                    if entry.get("identity") != config or not isinstance(entry.get("hypothesis"), str):
                        raise ValueError(f"Invalid hypothesis cache entry: {cached}")
                    prediction = entry["hypothesis"]
                    hits += 1
                else:
                    if adapter is None:
                        adapter = PhoneAdapter(device=device, revision=model_identity["revision"]) if kind == "phones" else ASRAdapter(asr_name, device=device, revision=model_identity["revision"])
                        if any(adapter.identity.get(k) != v for k, v in model_identity.items()):
                            raise ValueError("Loaded decoder identity differs from the resolved cache identity")
                        load_seconds = adapter.load_seconds
                    audio = _audio(record)
                    started = time.monotonic()
                    prediction = adapter.recognize(audio) if kind == "phones" else adapter.transcribe(audio)
                    elapsed_inference += time.monotonic() - started
                    if not isinstance(prediction, str):
                        raise ValueError("Decoder must return a string, including a genuine empty string")
                    pending = cached.with_suffix(".json.partial")
                    pending.write_text(json.dumps({"identity": config, "hypothesis": prediction}, ensure_ascii=False) + "\n")
                    pending.replace(cached)
                empty += not prediction.strip()
                enriched = dict(record)
                enriched[kind] = prediction
                enriched[kind + "_provenance"] = identity
                stream.write(json.dumps(enriched, ensure_ascii=False) + "\n")
                stream.flush()
                completed += 1
                if completed % 10 == 0:
                    from .io import write_json
                    write_json(output / "hypotheses-checkpoint.json", {"status": "running", "kind": kind,
                               "completed": completed, "total": len(records), "cache_hits": hits,
                               "empty_machine_hypotheses": empty, "inference_seconds": elapsed_inference})
                    print(json.dumps({"kind": kind, "completed": completed, "total": len(records), "cache_hits": hits}), flush=True)
        temporary.replace(destination)
    finally:
        if adapter is not None:
            adapter.close()
    report = {"status": "completed", "kind": kind, "n": completed, "cache_hits": hits,
              "model": identity, "inference_seconds": elapsed_inference,
              "load_seconds": load_seconds, "wall_seconds": time.monotonic() - started_job,
              "empty_machine_hypotheses": empty, "cache_dir": str(cache.resolve()),
              "screening_only": screening_only,
              "interpretation": "machine predictions, not human phonetic/transcript ground truth",
              "output": str(destination)}
    from .io import revision as code_revision, write_json
    report["code_commit"] = code_revision()
    write_json(output / "hypotheses-checkpoint.json", report)
    (output / "hypotheses-report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("out_dir")
    parser.add_argument("--kind", choices=("phones", "asr_text"), default="phones")
    parser.add_argument("--asr", default="whisper-small")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--revision", help="Full immutable 40-character generator model commit SHA")
    parser.add_argument("--cache-dir", help="Shared content-addressed hypothesis cache (local private artifacts)")
    parser.add_argument("--screening-only", action="store_true", help="Refuse any request outside train/dev")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    records = [json.loads(line) for line in Path(args.manifest).read_text().splitlines() if line.strip()]
    result = annotate_audio_hypotheses(records, args.out_dir, kind=args.kind, asr_name=args.asr,
                                      resume=args.resume, revision=args.revision, cache_dir=args.cache_dir,
                                      screening_only=args.screening_only, device=args.device)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()


