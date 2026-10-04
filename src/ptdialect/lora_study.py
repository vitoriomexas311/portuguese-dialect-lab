"""D35: gated CPU Whisper encoder LoRA detection, never ASR fine-tuning."""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import tempfile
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
        self.training = bool(enabled)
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


def _source_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _state_checksum(state):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
            raise DataError("Adapter state requires finite float32 named tensors")
        tensor = tensor.detach().cpu().contiguous()
        h.update(name.encode()); h.update(str(tensor.dtype).encode())
        h.update(json.dumps(list(tensor.shape)).encode()); h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def make_artifact_payload(model, labels, code_commit, training_digest):
    state = adapter_state(model)
    return dict(format_version=1, trainable_state=state, base_model=BASE_ID, base_revision=BASE_REVISION,
                config=dict(CONFIG), labels=list(labels), source_sha256=_source_hash(), code_commit=code_commit,
                training_digest=training_digest, feature_duration_seconds=10, state_sha256=_state_checksum(state))


def _atomic_torch_save(payload, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".checkpoint-", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            torch.save(payload, stream); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


def _checkpoint(model, optimizer, result, labels, history, best_state, completed_epochs, steps, microbatches, phase):
    """Private recovery state only; no base weights and no resume promise."""
    if _source_hash() != result["source_sha256"]:
        raise RuntimeError("D35 source changed; refuse checkpoint with inconsistent provenance")
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    if any(id(p) not in trainable for group in optimizer.param_groups for p in group["params"]):
        raise RuntimeError("Checkpoint optimizer contains a frozen base parameter")
    payload = dict(checkpoint_version=1, adapter_payload=make_artifact_payload(model, labels, result["code_commit"], result["training_digest"]),
                   optimizer_state=optimizer.state_dict(), torch_rng_state=torch.get_rng_state(),
                   completed_epochs=completed_epochs, optimizer_steps=steps, microbatches=microbatches,
                   history=list(history), best_adapter_state=best_state,
                   best_adapter_sha256=_state_checksum(best_state) if best_state is not None else None,
                   phase=phase, saved_at=utcnow(), resume_implemented=False)
    directory = Path(".artifacts/lora-checkpoints") / result["run_id"]
    target = directory / (f"epoch-{completed_epochs:02d}.pt" if phase == "epoch_complete" else "latest-step.pt")
    _atomic_torch_save(payload, target)
    return str(target)


def _read_artifact(path):
    path = Path(path)
    if path.suffix != ".pt" or not path.is_file():
        raise DataError("A local existing .pt adapter artifact is required")
    payload = torch.load(path, weights_only=True, map_location="cpu")
    required = {"format_version", "trainable_state", "base_model", "base_revision", "config", "labels", "source_sha256",
                "code_commit", "training_digest", "feature_duration_seconds", "state_sha256"}
    if not isinstance(payload, dict) or set(payload) != required or payload["format_version"] != 1:
        raise DataError("Unsupported adapter payload schema")
    if payload["base_model"] != BASE_ID or payload["base_revision"] != BASE_REVISION:
        raise DataError("Adapter base checkpoint pin mismatch")
    if payload["config"] != CONFIG or payload["feature_duration_seconds"] != 10:
        raise DataError("Adapter configuration/duration mismatch")
    if payload["source_sha256"] != _source_hash():
        raise DataError("Adapter wrapper source hash mismatch; review compatible code before loading")
    labels = payload["labels"]
    if not isinstance(labels, list) or len(labels) < 2 or any(not isinstance(x, str) or not x for x in labels) or len(set(labels)) != len(labels):
        raise DataError("Invalid adapter label order")
    for field, lengths in (("training_digest", {64}), ("code_commit", {40, 64})):
        value = payload[field]
        if not isinstance(value, str) or len(value) not in lengths or any(c not in "0123456789abcdef" for c in value):
            raise DataError(f"Invalid adapter provenance {field}")
    state = payload["trainable_state"]
    if not isinstance(state, dict) or len(state) != 10 or any(not isinstance(key, str) or not (key.startswith("encoder.layers.") and key.endswith((".q_proj.A", ".q_proj.B", ".v_proj.A", ".v_proj.B")) or key in {"head.weight", "head.bias"}) for key in state):
        raise DataError("Unexpected adapter/head state keys")
    hidden, rank = CONFIG["hidden_size"], CONFIG["rank"]
    for key, tensor in state.items():
        shape = (len(labels), 2 * hidden) if key == "head.weight" else (len(labels),) if key == "head.bias" else (rank, hidden) if key.endswith(".A") else (hidden, rank)
        if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape:
            raise DataError("Adapter/head parameter shape mismatch")
    if _state_checksum(state) != payload["state_sha256"]:
        raise DataError("Adapter state checksum mismatch")
    return payload


def _load_base_cached():
    from transformers import AutoFeatureExtractor, WhisperModel
    processor = AutoFeatureExtractor.from_pretrained(BASE_ID, revision=BASE_REVISION, local_files_only=True)
    pretrained = WhisperModel.from_pretrained(BASE_ID, revision=BASE_REVISION, local_files_only=True).cpu().eval()
    encoder = pretrained.get_encoder(); del pretrained
    return encoder, processor


def _model_from_payload(payload):
    encoder, processor = _load_base_cached()
    model = AudioLoRADetector(encoder, len(payload["labels"]), hidden_size=CONFIG["hidden_size"])
    expected = adapter_state(model); supplied = payload["trainable_state"]
    if set(expected) != set(supplied) or any(expected[k].shape != supplied[k].shape for k in expected):
        raise DataError("Adapter/head parameter keys or shapes mismatch")
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if parameter.requires_grad: parameter.copy_(supplied[name])
    return model.set_training(False), processor, list(payload["labels"])


def load_trained_adapter(path):
    """Load only a reviewed local adapter payload and its immutable cached base."""
    return _model_from_payload(_read_artifact(path))


def predict_audio_artifact(path, records_withoutlabels):
    """Return probabilities/runtime identity without labels or reference input.

    Only id/path are copied from each record. The model is disposed before return.
    """
    payload = _read_artifact(path)
    records = [{"id": row["id"], "path": row["path"]} for row in records_withoutlabels]
    if not records or len({r["id"] for r in records}) != len(records):
        raise DataError("Nonempty unique prediction record IDs are required")
    loaded_at = time.monotonic()
    model, processor, labels = _model_from_payload(payload)
    load_seconds = time.monotonic() - loaded_at
    started = time.monotonic(); values = []; audio_seconds = 0.
    try:
        model.set_training(False)
        with torch.inference_mode():
            for record in records:
                features, frames, duration = _input(record, processor, return_seconds=True)
                audio_seconds += duration
                values.append(model(features, frames).softmax(-1)[0].cpu().numpy())
        elapsed = time.monotonic() - started
        probabilities = np.asarray(values)
        identity = dict(labels=labels, base_model=BASE_ID, base_revision=BASE_REVISION, config=payload["config"],
                        source_sha256=payload["source_sha256"], training_code_commit=payload["code_commit"],
                        training_digest=payload["training_digest"], state_sha256=payload["state_sha256"],
                        artifact_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(), device="cpu",
                        inference_mode=True, model_load_seconds=load_seconds, pipeline_seconds=elapsed,
                        processed_audio_seconds=audio_seconds, pipeline_rtf=elapsed / audio_seconds if audio_seconds else None,
                        record_id_digest=digest([r["id"] for r in records]),
                        timing_scope="audio read/resample, processor, encoder, pooling and head; excludes model loading")
        return probabilities, identity
    finally:
        del model, processor
        gc.collect()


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


def _input(record, processor, return_seconds=False):
    from . import features
    features.MAX_SECONDS = 10
    audio = features._audio({"id": record["id"], "path": record["path"]})
    values = processor(audio, sampling_rate=16000, return_tensors="pt")["input_features"]
    frames = [max(1, int(math.ceil(len(audio) / 16000 * 50)))]
    return (values, frames, len(audio) / 16000) if return_seconds else (values, frames)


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
                  source_sha256=_source_hash(),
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
        encoder, processor = _load_base_cached()
        model = AudioLoRADetector(encoder, len(labels))
        before = frozen_fingerprint(model)
        adapters = [p for name, p in model.named_parameters() if p.requires_grad and not name.startswith("head.")]
        optimizer = torch.optim.AdamW([{"params": adapters, "lr": .0003}, {"params": model.head.parameters(), "lr": .001}], weight_decay=.01)
        lookup = {label: i for i, label in enumerate(labels)}
        weights = len(train) / (len(labels) * np.bincount([lookup[r["label"]] for r in train], minlength=len(labels)))
        class_weights = torch.tensor(weights, dtype=torch.float32)
        deadline = started + (300 if mode == "smoke" else 2700)
        _guard(deadline)
        best_loss, best_state, history = float("inf"), None, []
        training_started = time.monotonic(); steps = 0; microbatches = 0; completed_epochs = 0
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
                    if not torch.isfinite(loss): raise RuntimeError("D35 nonfinite training loss")
                    (loss / group_size).backward(); microbatches += 1
                    if (offset + 1) % 8 == 0 or offset + 1 == len(order):
                        optimizer.step(); optimizer.zero_grad(); steps += 1
                        if mode == "train" and steps % 10 == 0:
                            saved = _checkpoint(model, optimizer, result, labels, history, best_state, completed_epochs, steps, microbatches, "optimizer_progress")
                            result.update(history=list(history), progress={"current_epoch": epoch + 1, "completed_epochs": completed_epochs,
                                          "optimizer_steps": steps, "microbatches": microbatches,
                                          "last_training_loss": float(loss.detach()), "checkpoint": saved, "updated_at": utcnow()})
                            write_json(destination, result)
                    _guard(deadline)
                if mode == "train":
                    dev_loss, probability = _evaluate(model, dev, labels, processor, deadline)
                    history.append({"epoch": epoch + 1, "speaker_weighted_dev_loss": dev_loss})
                    improved = dev_loss < best_loss
                    if improved:
                        best_loss, best_state = dev_loss, adapter_state(model)
                    completed_epochs = epoch + 1
                    saved = _checkpoint(model, optimizer, result, labels, history, best_state, completed_epochs, steps, microbatches, "epoch_complete")
                    result.update(history=list(history), progress={"current_epoch": epoch + 1, "completed_epochs": completed_epochs,
                                  "optimizer_steps": steps, "microbatches": microbatches,
                                  "best_development_loss": best_loss, "checkpoint": saved, "updated_at": utcnow()})
                    write_json(destination, result)
                    if not improved: break  # Development-loss early stopping, never test.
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
            if _source_hash() != result["source_sha256"]:
                raise RuntimeError("D35 source changed during training; refuse mislabeled artifact")
            payload = make_artifact_payload(model, labels, result["code_commit"], result["training_digest"])
            torch.save(payload, artifact)
            result.update(model_artifact=str(artifact), adapter_state_sha256=payload["state_sha256"],
                          artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(), status="completed")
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
