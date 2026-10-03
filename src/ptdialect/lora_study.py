"""D35: gated CPU Whisper encoder LoRA detection, never ASR fine-tuning."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import resource
import time

import numpy as np
import torch
from torch import nn

from .benchmark import DataError, balanced_subset, validate_isolation
from .io import digest, read_jsonl, revision, utcnow, write_json
from .metrics import detection_metrics
from .runner import labeled_pool_split, time_limit

BASE_ID = "openai/whisper-small"
BASE_REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"
MEMORY_LIMIT = 10 * 1024**3
CONFIG = dict(rank=8, alpha=16, dropout=.1, adapter_lr=.0003, head_lr=.001,
              weight_decay=.01, epochs=3, batch_size=1, accumulation=8, device="cpu", max_seconds=10,
              target_layers="last_two_encoder_layers", target_projections=["q_proj", "v_proj"],
              pooling="valid_50fps_prefix_mean_population_std", hidden_size=768)


class LoRALinear(nn.Module):
    def __init__(self, base, rank=8, alpha=16, dropout=.1):
        super().__init__()
        self.base = base
        for p in base.parameters(): p.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / rank
        self.adapter_dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + nn.functional.linear(nn.functional.linear(self.adapter_dropout(x), self.A), self.B) * self.scale


class AudioLoRADetector(nn.Module):
    def __init__(self, encoder, n_classes, hidden_size=768):
        super().__init__()
        self.encoder = encoder
        for p in encoder.parameters(): p.requires_grad_(False)
        if len(encoder.layers) < 2:
            raise DataError("At least two encoder layers required")
        for layer in encoder.layers[-2:]:
            for name in ("q_proj", "v_proj"):
                setattr(layer.self_attn, name, LoRALinear(getattr(layer.self_attn, name)))
        self.head = nn.Linear(2 * hidden_size, n_classes)
        self.set_training(False)

    def set_training(self, enabled):
        self.encoder.eval()
        self.head.train(enabled)
        for module in self.encoder.modules():
            if isinstance(module, LoRALinear):
                module.adapter_dropout.train(enabled)
        return self

    def forward(self, input_features, valid_frames):
        states = self.encoder(input_features=input_features).last_hidden_state
        vectors = []
        for row, length in zip(states, valid_frames):
            valid = row[:max(1, min(int(length), row.shape[0]))]
            vectors.append(torch.cat([valid.mean(0), valid.std(0, unbiased=False)]))
        return self.head(torch.stack(vectors))


def frozen_fingerprint(model):
    h = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            h.update(name.encode()); h.update(parameter.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def adapter_state(model):
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}


def prepare_cohort(rows, seed=42, allow_exploratory=False):
    validate_isolation(rows)  # Test metadata structural check only; no test audio.
    train = [r for r in rows if r["split"] == "train"]
    dev = [r for r in rows if r["split"] == "dev"]
    labels = sorted({r["label"] for r in train} & {r["label"] for r in dev})
    minimum = 2 if allow_exploratory else 5
    labels = [label for label in labels if len({r["speaker_id"] for r in dev if r["label"] == label}) >= minimum and
              len({r["speaker_id"] for r in train if r["label"] == label}) >= 2]
    if len(labels) < 2: raise DataError("Insufficient supported train/dev labels")
    train = balanced_subset([r for r in train if r["label"] in labels], 150, seed=42)
    train, pool = labeled_pool_split(train, .8, seed)
    dev = balanced_subset([r for r in dev if r["label"] in labels], 50, seed=42)
    if {r["speaker_id"] for r in train} & {r["speaker_id"] for r in dev}:
        raise DataError("Training/development speaker overlap")
    return labels, train, dev, pool


def _peak_memory():
    import sys
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def _guard(deadline):
    if time.monotonic() >= deadline: raise TimeoutError("D35 elapsed compute cap reached")
    if _peak_memory() >= MEMORY_LIMIT: raise MemoryError("D35 peak process memory reached 10 GiB gate")


def _input(record, processor):
    from . import features
    features.MAX_SECONDS = 10
    audio = features._audio({"id": record["id"], "path": record["path"]})
    values = processor(audio, sampling_rate=16000, return_tensors="pt")["input_features"]
    return values, [max(1, int(math.ceil(len(audio) / 16000 * 50)))]


def _evaluate(model, records, labels, processor, deadline):
    model.set_training(False)
    probs, losses = [], []
    lookup = {label: i for i, label in enumerate(labels)}
    with torch.inference_mode():
        for record in records:
            _guard(deadline)
            values, frames = _input(record, processor)
            logits = model(values, frames)
            losses.append(float(nn.functional.cross_entropy(logits, torch.tensor([lookup[record["label"]]]))))
            probs.append(logits.softmax(-1)[0].numpy())
    from .metrics import speaker_weights
    loss = float(np.average(losses, weights=speaker_weights([r["speaker_id"] for r in records])))
    return loss, np.asarray(probs)


def run(mode, manifest, seed=42, allow_exploratory=False, smoke_record=None, output="results/experiments/D35"):
    started = time.monotonic(); stamp = utcnow().replace(":", "").replace("-", "").replace(".", "")
    run_id = f"D35-{mode}-s{seed}-{stamp}"
    destination = Path(output) / f"{run_id}.json"
    result = dict(run_id=run_id, method_id="D35", method_name="Whisper encoder LoRA detector", mode=mode,
                  status="running", code_commit=revision(), started_at=utcnow(), seed=seed, config=CONFIG,
                  base_model=BASE_ID, base_revision=BASE_REVISION,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  encoder_policy="end-to-end trained encoder adapters; frozen base; not ASR tuning",
                  feature="whisper_audio_lora",
                  evaluation_split="dev" if mode == "train" else "throughput_smoke")
    write_json(destination, result)
    try:
        labels, train, dev, pool = prepare_cohort(read_jsonl(manifest), seed, allow_exploratory)
        result.update(labels=labels, training_digest=digest([r["id"] for r in train]), evaluation_digest=digest([r["id"] for r in dev]),
                      training_speakers=len({r["speaker_id"] for r in train}), training_clips=len(train),
                      evaluation_clips=len(dev), excluded_pool_clips=len(pool), condition_seconds=10, labeled_fraction=.8,
                      benchmark_track="exploratory" if allow_exploratory else "primary",
                      label_levels=sorted({r.get("label_level", "unknown") for r in train + dev}))
        if mode == "train":
            if not smoke_record: raise DataError("Train requires a matching passed throughput smoke record")
            gate = json.loads(Path(smoke_record).read_text())
            if not gate.get("gate_passed") or any(gate.get(k) != result.get(k) for k in ("training_digest", "evaluation_digest", "base_revision", "source_sha256", "config")):
                raise DataError("Throughput smoke gate absent, failed or incompatible")
            result["smoke_record"] = str(smoke_record)
        torch.manual_seed(seed); torch.set_num_threads(2)
        from transformers import AutoFeatureExtractor, WhisperModel
        # Cached-only: missing assets block, never trigger model downloads.
        processor = AutoFeatureExtractor.from_pretrained(BASE_ID, revision=BASE_REVISION, local_files_only=True)
        pretrained = WhisperModel.from_pretrained(BASE_ID, revision=BASE_REVISION, local_files_only=True).cpu().eval()
        model = AudioLoRADetector(pretrained.get_encoder(), len(labels)); del pretrained
        before = frozen_fingerprint(model)
        adapters = [p for name, p in model.named_parameters() if p.requires_grad and not name.startswith("head.")]
        optimizer = torch.optim.AdamW([{"params": adapters, "lr": .0003}, {"params": model.head.parameters(), "lr": .001}], weight_decay=.01)
        lookup = {label: i for i, label in enumerate(labels)}
        weights = len(train) / (len(labels) * np.bincount([lookup[r["label"]] for r in train], minlength=len(labels)))
        class_weights = torch.tensor(weights, dtype=torch.float32)
        deadline = started + (300 if mode == "smoke" else 2700)
        _guard(deadline)
        best_loss, best_state, history = float("inf"), None, []
        training_started = time.monotonic(); steps = 0; microbatches = 0
        with time_limit(max(1, int(math.ceil(deadline - time.monotonic())))):
            for epoch in range(1 if mode == "smoke" else 3):
                model.set_training(True); optimizer.zero_grad()
                order = np.random.default_rng(seed + epoch).permutation(len(train))
                if mode == "smoke": order = np.resize(order, 16)
                for offset, idx in enumerate(order):
                    _guard(deadline)
                    record = train[int(idx)]; values, frames = _input(record, processor)
                    logits = model(values, frames)
                    # Accumulate eight batch-one gradients; final partial group
                    # uses its actual size instead of shrinking its update.
                    group_size = min(8, len(order) - (offset // 8) * 8)
                    loss = nn.functional.cross_entropy(logits, torch.tensor([lookup[record["label"]]]), weight=class_weights, reduction="sum")
                    (loss / group_size).backward(); microbatches += 1
                    if (offset + 1) % 8 == 0 or offset + 1 == len(order):
                        optimizer.step(); optimizer.zero_grad(); steps += 1
                    _guard(deadline)
                if mode == "train":
                    dev_loss, probability = _evaluate(model, dev, labels, processor, deadline)
                    history.append({"epoch": epoch + 1, "speaker_weighted_dev_loss": dev_loss})
                    if dev_loss < best_loss:
                        best_loss, best_state = dev_loss, adapter_state(model)
                    else:
                        break  # Development-loss early stopping, never test.
        elapsed = time.monotonic() - training_started
        if frozen_fingerprint(model) != before: raise RuntimeError("Frozen base weights changed")
        result.update(optimizer_steps=steps, microbatches=microbatches, peak_process_memory_bytes=_peak_memory(), history=history,
                      base_weights_unchanged=True, base_frozen_sha256=before, training_wall_seconds=elapsed, fit_seconds=elapsed,
                      fit_time_scope="end-to-end adapter/head training and epoch development-loss selection")
        if mode == "smoke":
            # Conservative evaluation allowance equals two forward-sized passes
            # per epoch, estimated using the slower measured training rate.
            estimate = elapsed / microbatches * 3 * (len(train) + 2 * len(dev))
            result.update(estimated_full_run_seconds=estimate, gate_passed=estimate <= 2700 and _peak_memory() < MEMORY_LIMIT,
                          status="smoke_passed" if estimate <= 2700 else "deferred_throughput")
        else:
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if parameter.requires_grad: parameter.copy_(best_state[name])
            evaluation_started = time.monotonic()
            _, probability = _evaluate(model, dev, labels, processor, deadline)
            result.update(metrics=detection_metrics([lookup[r["label"]] for r in dev], probability, [r["speaker_id"] for r in dev], labels),
                          predict_seconds=time.monotonic() - evaluation_started,
                          evaluation_audio_seconds=sum(min(float(r["duration"]), 10) for r in dev),
                          confidence_status="uncalibrated", selected_epoch=min(history, key=lambda r: r["speaker_weighted_dev_loss"])["epoch"])
            result["pipeline_inference_rtf"] = result["predict_seconds"] / result["evaluation_audio_seconds"]
            result["pipeline_latency_note"] = "Actual uncached CPU dev evaluation wall time includes audio read/resampling/processor/encoder/head plus dev-loss bookkeeping; excludes model loading."
            result["predictions"] = [{"id_hash": digest(r["id"])[:20], "speaker_hash": digest(r["speaker_id"])[:20],
                                      "reference": r["label"], "probabilities": p.tolist()} for r, p in zip(dev, probability)]
            artifact = Path(".artifacts/models") / f"{run_id}.pt"; artifact.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"trainable_state": adapter_state(model), "base_model": BASE_ID, "base_revision": BASE_REVISION,
                        "config": CONFIG, "labels": labels, "source_sha256": result["source_sha256"]}, artifact)
            result.update(model_artifact=str(artifact), status="completed")
    except Exception as exc:
        status = "timed_out" if isinstance(exc, TimeoutError) else "deferred_memory" if isinstance(exc, MemoryError) else "blocked_data" if isinstance(exc, DataError) else "blocked_dependency" if isinstance(exc, (ImportError, OSError)) else "failed"
        result.update(status=status, error=f"{type(exc).__name__}: {exc}", gate_passed=False, peak_process_memory_bytes=_peak_memory())
    result.update(finished_at=utcnow(), wall_seconds=time.monotonic() - started)
    write_json(destination, result)
    print(json.dumps({"output": str(destination), "status": result["status"], "gate_passed": result.get("gate_passed"), "error": result.get("error")}, indent=2))
    return result, destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "train"), required=True)
    parser.add_argument("--manifest", required=True); parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-exploratory", action="store_true"); parser.add_argument("--smoke-record")
    args = parser.parse_args(); run(args.mode, args.manifest, args.seed, args.allow_exploratory, args.smoke_record)


if __name__ == "__main__": main()
