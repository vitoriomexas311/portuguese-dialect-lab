"""Local-only ASR/translation adapters and auditable bounded benchmarks.

Run ``python -m ptdialect.downstream --help``. Predictions and references are
written locally; never commit a run directory without its redistribution audit.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import resource
import subprocess
import time
import unicodedata
from pathlib import Path

import numpy as np

from .features import MAX_SECONDS, SAMPLE_RATE, _audio

ASR_MODELS = {
    "whisper-small": "openai/whisper-small",
    "whisper-medium": "openai/whisper-medium",
    "whisper-large-v3": "openai/whisper-large-v3",
    "whisper-turbo": "openai/whisper-large-v3-turbo",
    "parakeet": "nvidia/parakeet-tdt-0.6b-v3",
}
TRANSLATION_MODELS = {"opusmt": "Helsinki-NLP/opus-mt-ROMANCE-en"}


def normalize_transcript(text: str) -> str:
    """Lowercase and drop punctuation; keep accents, numbers and lexical words."""
    text = unicodedata.normalize("NFC", text).lower()
    return " ".join("".join(" " if unicodedata.category(c).startswith("P") else c for c in text).split())


def _model_identity(model_id: str, revision: str | None = None) -> dict:
    # A full immutable commit is already the requested identity. Resolving it
    # through model_info unnecessarily requires network access before the
    # staged, revision-specific from_pretrained cache can be opened.
    if isinstance(revision, str) and len(revision) == 40 and all(c in '0123456789abcdef' for c in revision):
        return {"model_id": model_id, "revision": revision}
    from huggingface_hub import HfApi
    return {"model_id": model_id, "revision": HfApi().model_info(model_id, revision=revision, timeout=30).sha}


def _dispose() -> None:
    import torch
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class ASRAdapter:
    def __init__(self, name: str, *, device: str = "cpu", task: str = "transcribe", revision: str | None = None):
        if name not in ASR_MODELS:
            raise ValueError(f"Unknown ASR: {name}")
        if task not in ("transcribe", "translate"):
            raise ValueError(f"Unknown speech task: {task}")
        if task == "translate" and (name == "whisper-turbo" or name == "parakeet"):
            raise ValueError(f"{name} is not a direct speech translation model")
        import torch
        from transformers import AutoProcessor, WhisperForConditionalGeneration
        self.name, self.task, self.device = name, task, device
        self.identity = _model_identity(ASR_MODELS[name], revision)
        self.identity.update(asr_name=name, task=task)
        started = time.monotonic()
        model_id, revision = self.identity["model_id"], self.identity["revision"]
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        if name == "parakeet":
            from transformers import AutoModel
            self.model = AutoModel.from_pretrained(model_id, revision=revision)
        else:
            self.model = WhisperForConditionalGeneration.from_pretrained(model_id, revision=revision)
        self.model = self.model.to(device).eval()
        self.load_seconds = time.monotonic() - started
        self.torch = torch

    def transcribe(self, audio: np.ndarray, prompt: str | None = None) -> str:
        inputs = self.processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt", return_attention_mask=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        kwargs = {"max_new_tokens": 256, "do_sample": False}
        if self.name != "parakeet":
            kwargs.update(language="portuguese", task=self.task)
            if prompt:
                kwargs["prompt_ids"] = self.processor.get_prompt_ids(prompt, return_tensors="pt").to(self.device)
        elif prompt:
            raise ValueError("Parakeet adapter has no supported dialect prompt mechanism")
        with self.torch.inference_mode():
            result = self.model.generate(**inputs, **kwargs)
        return self.processor.batch_decode(result, skip_special_tokens=True)[0].strip()

    def close(self):
        del self.model
        _dispose()


class TranslationAdapter:
    def __init__(self, name: str = "opusmt", *, device: str = "cpu", revision: str | None = None):
        if name not in TRANSLATION_MODELS:
            raise ValueError(f"Unknown translator: {name}")
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.identity = _model_identity(TRANSLATION_MODELS[name], revision)
        self.device, self.torch = device, torch
        started = time.monotonic()
        self.tokenizer = AutoTokenizer.from_pretrained(self.identity["model_id"], revision=self.identity["revision"])
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.identity["model_id"], revision=self.identity["revision"]).to(device).eval()
        self.load_seconds = time.monotonic() - started

    def translate(self, text: str) -> str:
        if not text.strip():
            return ""
        inputs = self.tokenizer(text, return_tensors="pt", truncation=False)
        maximum = min(getattr(self.tokenizer, "model_max_length", 512), 512)
        if inputs["input_ids"].shape[-1] > maximum:
            raise ValueError(f"Translator input exceeds {maximum} tokens; segment explicitly, never silently truncate")
        with self.torch.inference_mode():
            outputs = self.model.generate(**{k: v.to(self.device) for k, v in inputs.items()},
                                          max_new_tokens=256, do_sample=False, num_beams=4)
        return self.tokenizer.batch_decode(outputs, skip_special_tokens=True)[0].strip()

    def close(self):
        del self.model
        _dispose()


def score_predictions(rows: list[dict], *, english_references_human: bool = False) -> dict:
    """Reference metrics only, never use the evaluated model as its own judge."""
    import jiwer
    result = {}
    asr = [r for r in rows if isinstance(r.get("reference_pt"), str) and r["reference_pt"].strip()
           and r.get("task") == "transcribe"]
    if asr:
        refs, hyps = [r["reference_pt"] for r in asr], [r["prediction"] for r in asr]
        normalized_refs = [normalize_transcript(t) for t in refs]
        normalized_hyps = [normalize_transcript(t) for t in hyps]
        result["asr"] = {"n": len(asr), "raw_wer": jiwer.wer(refs, hyps),
                         "normalized_wer": jiwer.wer(normalized_refs, normalized_hyps),
                         "normalized_cer": jiwer.cer(normalized_refs, normalized_hyps)}
    translated = [r for r in rows if isinstance(r.get("reference_en"), str)
                  and r["reference_en"].strip() and isinstance(r.get("translation"), str)]
    if translated and english_references_human:
        from sacrebleu.metrics import BLEU, CHRF
        bleu, chrf = BLEU(), CHRF(word_order=2)
        refs, hyps = [r["reference_en"] for r in translated], [r["translation"] for r in translated]
        result["translation"] = {"n": len(translated), "sacrebleu": bleu.corpus_score(hyps, [refs]).score,
                                 "chrf_plus_plus": chrf.corpus_score(hyps, [refs]).score,
                                 "bleu_signature": str(bleu.get_signature()), "chrf_signature": str(chrf.get_signature())}
    else:
        result["translation"] = {"status": "unmeasured", "reason": "No paired translation hypotheses and English references" if not translated else "Human English reference provenance not verified"}
    return result


def benchmark(records: list[dict], out_dir: str | Path, *, asr_name: str = "whisper-small",
              translator: str | None = None, task: str = "transcribe", device: str = "cpu",
              prompts: dict[str, str] | None = None, english_references_human: bool = False) -> dict:
    """Bounded run: first 10 s/clip, one model at a time, separate cold load/warmup."""
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "predictions.jsonl").exists():
        raise FileExistsError("Use a fresh run directory; never overwrite benchmark evidence")
    if not records:
        raise ValueError("No records for downstream benchmark")
    if translator is not None and task != "transcribe":
        raise ValueError("Cannot apply a Portuguese text translator after direct English speech translation")
    # Never score a full-recording reference against clipped audio. Short records
    # are eligible; clipped ones remain qualitative unless aligned text supplied.
    rows = []
    adapter = ASRAdapter(asr_name, device=device, task=task)
    model_identity, load_seconds = adapter.identity, adapter.load_seconds
    started = time.monotonic()
    try:
        adapter.transcribe(_audio(records[0]))
        warmup_seconds = time.monotonic() - started
        for record in records:
            audio = _audio(record)
            started = time.monotonic()
            prediction = adapter.transcribe(audio, (prompts or {}).get(record["id"]))
            elapsed = time.monotonic() - started
            duration = len(audio) / SAMPLE_RATE
            aligned = float(record.get("duration", MAX_SECONDS + 1)) <= MAX_SECONDS
            row = {"id": record["id"], "task": task, "prediction": prediction,
                   "audio_sha256": hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest(),
                   "duration_processed": duration, "inference_seconds": elapsed,
                   "real_time_factor": elapsed / duration,
                   "reference_pt": record.get("text") if aligned else None,
                   "reference_en": record.get("english") if aligned else None,
                   "reference_exclusion": None if aligned else "unverified alignment after 10s clipping"}
            if task == "translate":
                row["translation"] = prediction
            rows.append(row)
    finally:
        adapter.close()
    translation_identity = None
    if translator is not None:
        mt = TranslationAdapter(translator, device=device)
        translation_identity = mt.identity
        try:
            for row in rows:
                started = time.monotonic()
                row["translation"] = mt.translate(row["prediction"])
                row["translation_seconds"] = time.monotonic() - started
        finally:
            mt.close()
    with (output / "predictions.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes = peak if platform.system() == "Darwin" else peak * 1024
    report = {"asr": model_identity, "translation": translation_identity, "task": task,
              "code_commit": commit, "device": device, "max_seconds": MAX_SECONDS,
              "n": len(rows), "cold_load_seconds": load_seconds, "warmup_seconds": warmup_seconds,
              "processed_audio_seconds": sum(r["duration_processed"] for r in rows),
              "inference_seconds": sum(r["inference_seconds"] for r in rows),
              "process_peak_rss_bytes": peak_bytes, "peak_rss_scope": "whole process; not isolated model allocation",
              "metrics": score_predictions(rows, english_references_human=english_references_human)}
    report["real_time_factor"] = report["inference_seconds"] / report["processed_audio_seconds"]
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--asr", choices=ASR_MODELS, default="whisper-small")
    parser.add_argument("--translator", choices=TRANSLATION_MODELS)
    parser.add_argument("--task", choices=["transcribe", "translate"], default="transcribe")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--split", choices=["train", "dev", "test", "exploratory"], default="dev")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--english-references-human", action="store_true",
                        help="Enable MT metrics only after verifying English references are human ground truth")
    args = parser.parse_args()
    records = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    records = [r for r in records if r["split"] == args.split][:args.limit]
    print(json.dumps(benchmark(records, args.out_dir, asr_name=args.asr, translator=args.translator,
                               task=args.task, device=args.device,
                               english_references_human=args.english_references_human), indent=2))


if __name__ == "__main__":
    main()
