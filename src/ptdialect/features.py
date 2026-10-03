"""Deterministic, label-blind acoustic and frozen speech representations.

Text methods receive hypothesis strings, never manifest reference transcripts.
All learned transformations (scalers, vectorizers, quantizers) belong to a fitted
training pipeline, not this module. Model downloads are explicit on first use.
"""
from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

SCHEMA = "features-v1"
SAMPLE_RATE = 16000
MAX_SECONDS = 10
MODELS = {
    "wav2vec2": "facebook/wav2vec2-base",
    "xlsr": "facebook/wav2vec2-xls-r-300m",
    "wavlm": "microsoft/wavlm-base-plus",
    "hubert": "facebook/hubert-base-ls960",
    "whisper": "openai/whisper-small",
    "ecapa": "speechbrain/spkrec-ecapa-voxceleb",
}
MODEL_REVISIONS: dict[str, str] = {}
FEATURE_BLOCKS = {
    "mfcc": (140,), "prosody": (34,), "acoustic": (140, 34),
    "logmel": (8192,), "wav2vec2": (1536,), "xlsr": (2048,), "xlsr_mean": (1024,),
    "wavlm": (1536,), "hubert": (1536,), "whisper": (1536,),
    "ecapa": (192,), "xlsr_layers": (4096,), "xlsr_sequence": (32768,),
    "acoustic_xlsr": (174, 2048), "multi_encoder": (2048, 1536, 1536),
    "acoustic_text": (174, 1),
}


class FeatureUnavailable(RuntimeError):
    """An actual dependency or genuine inference feature is unavailable."""


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _versions() -> dict:
    result = {}
    for name in ("numpy", "librosa", "soundfile", "torch", "transformers"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "missing"
    return result


def _identity(name: str) -> dict:
    base = {"schema": SCHEMA, "feature": name, "sample_rate": SAMPLE_RATE,
            "max_seconds": MAX_SECONDS, "versions": _versions(),
            "device": os.environ.get("PTDIALECT_DEVICE", "cpu"), "dtype": "float32",
            "implementation_sha256": _digest(Path(__file__))}
    model_name = "xlsr" if name.startswith("xlsr_") else name
    if model_name in MODELS:
        from huggingface_hub import HfApi
        revision = MODEL_REVISIONS.get(MODELS[model_name])
        if revision is not None:
            if not isinstance(revision, str) or len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
                raise ValueError("Pinned feature revisions must be immutable 40-character commit SHAs")
        else:
            try:
                revision = HfApi().model_info(MODELS[model_name], timeout=30).sha
            except Exception as exc:
                raise FeatureUnavailable(f"Cannot resolve pinned model identity {MODELS[model_name]}: {exc}") from exc
        base.update(model_id=MODELS[model_name], revision=revision)
    return base


def _audio(record: dict) -> np.ndarray:
    import librosa
    import soundfile as sf
    path = Path(record["path"])
    with sf.SoundFile(path) as stream:
        rate = stream.samplerate
        start = float(record.get("start", 0.0))
        end = float(record.get("end", len(stream) / rate))
        if not np.isfinite([start, end]).all() or start < 0 or end <= start:
            raise ValueError(f"Invalid audio segment for {record['id']}")
        stream.seek(min(len(stream), int(round(start * rate))))
        frames = min(int(round((end - start) * rate)), rate * MAX_SECONDS)
        samples = stream.read(frames=frames, dtype="float32", always_2d=True)
    y = samples.mean(axis=1)
    if not len(y) or not np.isfinite(y).all():
        raise ValueError(f"Empty/non-finite audio: {record['id']}")
    if rate != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=rate, target_sr=SAMPLE_RATE)
    return np.asarray(y, dtype=np.float32)


def _stats(values: np.ndarray) -> np.ndarray:
    a = np.asarray(values)
    if not a.size:
        return np.zeros(5, dtype=np.float32)
    return np.asarray([a.mean(), a.std(), *np.quantile(a, [.1, .5, .9])], dtype=np.float32)


def _acoustic(y: np.ndarray, name: str) -> np.ndarray:
    import librosa
    if name == "acoustic":
        return np.concatenate([_acoustic(y, "mfcc"), _acoustic(y, "prosody")])
    if name == "mfcc":
        mfcc = librosa.feature.mfcc(y=y, sr=SAMPLE_RATE, n_mfcc=20, n_fft=512, hop_length=160)
        # width=3 works on short but valid utterances; nearest avoids short-input interpolation errors.
        delta = librosa.feature.delta(mfcc, width=3, mode="nearest")
        return np.concatenate([np.concatenate([_stats(row) for row in mfcc]),
                               delta.mean(axis=1), delta.std(axis=1)]).astype(np.float32)
    if name == "logmel":
        mel = librosa.feature.melspectrogram(y=y, sr=SAMPLE_RATE, n_fft=512, hop_length=160, n_mels=64)
        mel = librosa.power_to_db(mel, ref=1.0)
        return _temporal_pool(mel.T, 128).T.reshape(-1).astype(np.float32)
    if name == "prosody":
        hop = 320
        rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]
        f0 = librosa.yin(y, fmin=60, fmax=500, sr=SAMPLE_RATE, frame_length=1024, hop_length=hop)
        active = rms > max(float(rms.max()) * .05, 1e-5)
        groups = [np.log(f0[active]), rms,
                  librosa.feature.zero_crossing_rate(y, frame_length=1024, hop_length=hop)[0],
                  librosa.feature.spectral_centroid(y=y, sr=SAMPLE_RATE, n_fft=1024, hop_length=hop)[0],
                  librosa.feature.spectral_bandwidth(y=y, sr=SAMPLE_RATE, n_fft=1024, hop_length=hop)[0],
                  librosa.feature.spectral_rolloff(y=y, sr=SAMPLE_RATE, n_fft=1024, hop_length=hop)[0]]
        # "active" is an energy proxy, not ground-truth voicing or a linguistic annotation.
        tail = [active.mean(), 1 - active.mean(), active.sum() * hop / SAMPLE_RATE, len(y) / SAMPLE_RATE]
        return np.concatenate([*[_stats(g) for g in groups], np.asarray(tail, dtype=np.float32)])
    raise FeatureUnavailable(f"Unknown acoustic feature: {name}")


def _temporal_pool(states: np.ndarray, bins: int) -> np.ndarray:
    """Mean within equal-duration bins; repeat nearest frame for empty bins."""
    states = np.asarray(states)
    if not len(states):
        raise ValueError("Encoder produced no frames")
    edges = np.linspace(0, len(states), bins + 1)
    rows = []
    for left, right in zip(edges[:-1], edges[1:]):
        lo, hi = int(left), int(right)
        rows.append(states[lo:hi].mean(axis=0) if hi > lo else states[min(lo, len(states)-1)])
    return np.asarray(rows, dtype=np.float32)


@contextmanager
def _model_lock(cache: Path):
    import fcntl
    with (cache / ".model.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


class _FrozenEncoder:
    def __init__(self, name: str, identity: dict, cache: Path):
        import torch
        from transformers import AutoFeatureExtractor, AutoModel, WhisperModel
        self.name, self.torch = name, torch
        # CPU is the reproducible default; coordinator may explicitly opt into MPS.
        self.device = os.environ.get("PTDIALECT_DEVICE", "cpu")
        model_id, revision = identity["model_id"], identity["revision"]
        if name == "ecapa":
            try:
                from speechbrain.inference.speaker import EncoderClassifier
            except ImportError as exc:
                raise FeatureUnavailable("ecapa requires optional speechbrain; no substitute was used") from exc
            from huggingface_hub import snapshot_download
            snapshot = snapshot_download(model_id, revision=revision)
            self.model = EncoderClassifier.from_hparams(source=snapshot, savedir=str(cache / "speechbrain"),
                                                        run_opts={"device": self.device})
            self.processor = None
        else:
            self.processor = AutoFeatureExtractor.from_pretrained(model_id, revision=revision)
            cls = WhisperModel if name == "whisper" else AutoModel
            self.model = cls.from_pretrained(model_id, revision=revision).to(self.device).eval()

    def __call__(self, y: np.ndarray) -> np.ndarray:
        torch = self.torch
        with torch.inference_mode():
            if self.name == "ecapa":
                return self.model.encode_batch(torch.from_numpy(y).unsqueeze(0).to(self.device)).cpu().numpy().reshape(-1)
            values = self.processor(y, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            values = {k: v.to(self.device) for k, v in values.items()}
            if self.name == "whisper":
                hidden = self.model.get_encoder()(values["input_features"]).last_hidden_state[0]
                # Whisper pads to 30 s; discard padded encoder frames before pooling.
                valid = max(1, min(hidden.shape[0], int(np.ceil(len(y) / SAMPLE_RATE * 50))))
                states = hidden[:valid].cpu().numpy()
            else:
                output = self.model(**values, output_hidden_states=self.name == "xlsr_layers")
                if self.name == "xlsr_layers":
                    return np.concatenate([h[0].mean(dim=0).cpu().numpy() for h in output.hidden_states[-4:]])
                states = output.last_hidden_state[0].cpu().numpy()
            if self.name == "xlsr_sequence":
                return _temporal_pool(states, 32).reshape(-1)
            if self.name == "xlsr_mean":
                return states.mean(axis=0).astype(np.float32)
            return np.concatenate([states.mean(axis=0), states.std(axis=0)]).astype(np.float32)


def build_features(records: list[dict], name: str, cache_dir: str | Path) -> tuple[np.ndarray, list[str]]:
    """Return rows in exactly input order, without fitting on labels or references.

    Cache objects include content hashes, extractor source/version identity and
    resolved model revision. A failure never silently changes representation.
    """
    ids = [r["id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate manifest IDs")
    if name in ("text_char", "text_word", "phone_ngram"):
        field = "phones" if name == "phone_ngram" else "asr_text"
        if any(not isinstance(r.get(field), str) or not r[field].strip() for r in records):
            raise FeatureUnavailable(f"blocked_data: {name} requires genuine inference field {field!r}; reference text is forbidden")
        return np.asarray([r[field] for r in records], dtype=object), ids
    if name == "acoustic_text":
        acoustic, _ = build_features(records, "acoustic", cache_dir)
        text, _ = build_features(records, "text_char", cache_dir)
        result = np.empty((len(records), 175), dtype=object)
        result[:, :174] = acoustic
        result[:, -1] = text
        return result, ids
    fusion = {"acoustic_xlsr": ("acoustic", "xlsr"),
              "multi_encoder": ("xlsr", "wavlm", "whisper")}
    if name in fusion:
        # Recursive calls dispose each model before the next model loads.
        return np.concatenate([build_features(records, part, cache_dir)[0] for part in fusion[name]], axis=1), ids
    if name not in FEATURE_BLOCKS:
        raise FeatureUnavailable(f"Unsupported feature {name!r}; available: {sorted(FEATURE_BLOCKS)}")
    width = sum(FEATURE_BLOCKS[name])
    if not records:
        return np.empty((0, width), dtype=np.float32), ids
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    identity = _identity(name)
    identity_json = json.dumps(identity, sort_keys=True)
    paths = []
    for record in records:
        segment = json.dumps({"start": record.get("start", 0), "end": record.get("end")}, sort_keys=True)
        key = hashlib.sha256((identity_json + _digest(Path(record["path"])) + segment).encode()).hexdigest()
        paths.append(cache / f"{key}.npz")
    rows: list[np.ndarray | None] = [None] * len(records)
    missing = []
    for i, path in enumerate(paths):
        if path.exists():
            with np.load(path, allow_pickle=False) as stored:
                row = stored["features"]
            if row.shape != (width,) or not np.isfinite(row).all():
                raise ValueError(f"Invalid cached feature object: {path}")
            rows[i] = row
        else:
            missing.append(i)
    encoder = None
    started = time.monotonic()
    load_seconds = 0.0
    inference_seconds = 0.0
    processed_audio_seconds = 0.0
    with _model_lock(cache):
        try:
            if missing and "model_id" in identity:
                load_started = time.monotonic()
                encoder = _FrozenEncoder(name, identity, cache)
                load_seconds = time.monotonic() - load_started
            for i in missing:
                y = _audio(records[i])
                processed_audio_seconds += len(y) / SAMPLE_RATE
                inference_started = time.monotonic()
                row = encoder(y) if encoder is not None else _acoustic(y, name)
                inference_seconds += time.monotonic() - inference_started
                row = np.asarray(row, dtype=np.float32).reshape(-1)
                if row.shape != (width,) or not np.isfinite(row).all():
                    raise ValueError(f"Bad feature shape/non-finite values for {ids[i]}: {row.shape}, expected {(width,)}")
                temp = paths[i].with_suffix(f".{os.getpid()}.tmp.npz")
                np.savez_compressed(temp, features=row)
                temp.replace(paths[i])
                paths[i].with_suffix(".json").write_text(identity_json + "\n")
                rows[i] = row
        finally:
            if encoder is not None:
                del encoder
                gc.collect()
                import torch
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    event = {"identity": identity, "rows": len(records), "computed": len(missing),
             "cache_hits": len(records)-len(missing), "elapsed_seconds": time.monotonic()-started,
             "model_load_seconds": load_seconds, "inference_seconds": inference_seconds,
             "processed_audio_seconds": processed_audio_seconds,
             "real_time_factor": inference_seconds / processed_audio_seconds if processed_audio_seconds else None,
             "timing_condition": "cold first inference included; cache hits excluded"}
    with (cache / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(event, sort_keys=True) + "\n")
    return np.stack(rows).astype(np.float32), ids
