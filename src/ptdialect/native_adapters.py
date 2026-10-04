"""Synchronous native ASR adapters; explicit candidates, persistent local evidence."""
from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from . import cpp_runtime, nemo_runtime


class NativeAdapterError(RuntimeError):
    """A native run failed; its local evidence directory remains available."""


def _audio(audio: np.ndarray) -> np.ndarray:
    if not isinstance(audio, np.ndarray) or audio.ndim != 1 or audio.dtype.kind != "f":
        raise ValueError("Native adapter expects a one-dimensional floating NumPy waveform at 16 kHz")
    if not 0 < len(audio) <= 30 * 16000 or not np.isfinite(audio).all():
        raise ValueError("Native adapter requires finite audio of positive duration and at most thirty seconds")
    with np.errstate(over="ignore"):
        samples = np.asarray(audio, dtype=np.float32)
    if not np.isfinite(samples).all():
        raise ValueError("Audio cannot be represented as finite float32 samples")
    return samples


def _pins(model: dict, runtime: dict, backend: str) -> dict:
    return {"model_id": model["model_id"], "revision": model["revision"], "sha256": model["sha256"],
            "source_revision": runtime["source_revision" if backend == "whisper.cpp" else "revision"]}


def _validate_pins(declared: dict | None, actual: dict) -> None:
    if declared is None:
        return
    if not isinstance(declared, dict) or set(declared) != set(actual):
        raise ValueError(f"Candidate pins must contain exactly {sorted(actual)}")
    mismatches = [key for key in actual if declared[key] != actual[key]]
    if mismatches:
        raise ValueError(f"Candidate checkpoint/runtime pin mismatch: {mismatches}")


class _NativeAdapter:
    load_seconds = None

    def _initialize(self, *, model: dict, runtime: dict, backend: str, device: str,
                    task: str, pins: dict | None, evidence_root: str | Path,
                    timeout_seconds: int, validation_seconds: float):
        if device not in {"metal", "cpu"}:
            raise ValueError("Native device must explicitly be metal or cpu")
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int) or not 1 <= timeout_seconds <= 600:
            raise ValueError("Native per-call timeout must be an integer from one to 600 seconds")
        actual = _pins(model, runtime, backend)
        _validate_pins(pins, actual)
        self.backend, self.device, self.task = backend, device, task
        self.timeout_seconds = timeout_seconds
        self._expected_pins = actual
        self._runtime = runtime
        self._evidence_root = Path(evidence_root).expanduser().resolve() / uuid.uuid4().hex
        self._lock = threading.Lock()
        self._closed = False
        self.calls = []
        self.last_result = None
        self.identity = {**actual, "backend": backend, "device": device, "task": task,
                         "model": model, "runtime": runtime,
                         "context_lifetime": "lazy native model load and process exit on each transcribe call",
                         "load_seconds": None,
                         "validation_seconds": validation_seconds,
                         "evidence_root": str(self._evidence_root),
                         "preprocessing": "adapter writes float32 WAV16k; native wrapper performs PCM16 conversion once"}

    def _execute(self, samples: np.ndarray, prompt: str | None) -> str:
        import soundfile as sf
        directory = self._evidence_root / f"call-{len(self.calls):04d}-{uuid.uuid4().hex[:8]}"
        directory.mkdir(parents=True)
        source = directory / "input.float.wav"
        sf.write(source, samples, 16000, subtype="FLOAT", format="WAV")
        call = {"directory": str(directory), "sample_rate": 16000, "samples": len(samples),
                "audio_array_sha256": hashlib.sha256(samples.astype("<f4", copy=False).tobytes()).hexdigest(),
                "status": "running"}
        self.calls.append(call)
        started = time.monotonic()
        try:
            result = self._run(source, directory / "native", prompt)
            self.last_result = result
            call.update(status=result.get("status", "failed"), report_path=str(directory / "native/report.json"))
            if result.get("status") != "completed" or result.get("process_exit_code") != 0:
                raise NativeAdapterError(f"Native run {result.get('status')}: {result.get('error', 'nonzero exit')}; evidence {directory}")
            if result.get("device_requested") != self.device:
                raise NativeAdapterError("Native run did not record the requested device")
            if self.device == "metal" and result.get("metal_acceleration_claim") is not True:
                raise NativeAdapterError("Requested Metal execution was not verified; no silent CPU fallback")
            _validate_pins(self._expected_pins, _pins(result["model"], result["runtime"], self.backend))
            if result["runtime"]["binary_sha256"] != self._runtime["binary_sha256"] or result["runtime"].get("library_sha256") != self._runtime.get("library_sha256"):
                raise NativeAdapterError("Native executable/libraries changed after adapter validation")
            predictions = result.get("predictions")
            if not isinstance(predictions, list) or len(predictions) != 1 or not isinstance(predictions[0].get("text"), str):
                raise NativeAdapterError(f"Native run omitted its one-file text prediction; evidence {directory}")
            call["status"] = "completed"
            return predictions[0]["text"]
        except Exception as exc:
            call["status"] = "failed"
            call.update(error_type=type(exc).__name__, error=str(exc))
            raise
        finally:
            call["wall_seconds"] = time.monotonic() - started
            (directory / "adapter-call.json").write_text(json.dumps(call, indent=2) + "\n")

    def transcribe(self, audio: np.ndarray, prompt: str | None = None) -> str:
        samples = _audio(audio)
        self._validate_prompt(prompt)
        with self._lock:
            if self._closed:
                raise NativeAdapterError("Native adapter is closed")
            return self._execute(samples, prompt)

    def close(self):
        # Acquiring the same lock waits for an in-flight native process to exit.
        # Evidence is retained; these objects own no persistent model subprocess.
        with self._lock:
            self._closed = True


class NativeWhisperAdapter(_NativeAdapter):
    def __init__(self, model: str = "small", *, device: str = "metal", beam_size: int = 5,
                 task: str = "transcribe", pins: dict | None = None,
                 model_dir: str | Path = ".artifacts/models/whisper.cpp",
                 binary: str | Path = ".artifacts/tools/whisper.cpp/build/bin/whisper-cli",
                 evidence_root: str | Path = ".artifacts/native-adapters", timeout_seconds: int = 180):
        if model not in cpp_runtime.MODEL_HASHES or task not in {"transcribe", "translate"}:
            raise ValueError("Unsupported native Whisper model/task")
        if task == "translate" and "turbo" in model:
            raise ValueError("Native Whisper turbo does not support direct speech translation")
        if isinstance(beam_size, bool) or not isinstance(beam_size, int) or not 1 <= beam_size <= 10:
            raise ValueError("Whisper beam size must be an integer from one to ten")
        self.model_name, self.beam_size = model, beam_size
        self.model_dir, self.binary = Path(model_dir).expanduser().resolve(), Path(binary).expanduser().resolve()
        started = time.monotonic()
        runtime = cpp_runtime.build_identity(self.binary)
        identity = cpp_runtime.model_identity(model, self.model_dir, download=False)
        self._initialize(model=identity, runtime=runtime, backend="whisper.cpp", device=device, task=task,
                         pins=pins, evidence_root=evidence_root, timeout_seconds=timeout_seconds,
                         validation_seconds=time.monotonic() - started)
        self.identity.update(asr_name=model, beam_size=beam_size)

    def _validate_prompt(self, prompt):
        if prompt is not None and not isinstance(prompt, str):
            raise ValueError("Whisper prompt must be text or None")

    def _run(self, source, output, prompt):
        return cpp_runtime.transcribe_batch([source], output, model_name=self.model_name,
                                            model_dir=self.model_dir, binary=self.binary, device=self.device,
                                            task=self.task, beam_size=self.beam_size, threads=4,
                                            prompt=prompt, timeout_seconds=self.timeout_seconds)


class NativeParakeetAdapter(_NativeAdapter):
    def __init__(self, *, device: str = "metal", task: str = "transcribe", pins: dict | None = None,
                 model_path: str | Path = ".artifacts/models/parakeet/parakeet-tdt-0.6b-v3.q8_0.gguf",
                 binary: str | Path = ".artifacts/tools/NeMo-Speech.cpp/build/metal-asr/bin/nemo-speech",
                 evidence_root: str | Path = ".artifacts/native-adapters", timeout_seconds: int = 180):
        if task != "transcribe":
            raise ValueError("Parakeet adapter supports ASR only; direct translation is unsupported")
        self.model_path, self.binary = Path(model_path).expanduser().resolve(), Path(binary).expanduser().resolve()
        started = time.monotonic()
        runtime = nemo_runtime.build_identity(self.binary)
        identity = nemo_runtime.model_identity(self.model_path)
        self._initialize(model=identity, runtime=runtime, backend="nemo", device=device, task=task,
                         pins=pins, evidence_root=evidence_root, timeout_seconds=timeout_seconds,
                         validation_seconds=time.monotonic() - started)
        self.identity["asr_name"] = "parakeet"

    def _validate_prompt(self, prompt):
        if prompt is not None:
            raise ValueError("Parakeet dialect prompting is unsupported")

    def _run(self, source, output, prompt):
        return nemo_runtime.transcribe_batch([source], output, binary=self.binary, model_path=self.model_path,
                                             device=self.device, threads=4, timeout_seconds=self.timeout_seconds)


def create_native_adapter(candidate: dict):
    """Construct only an explicitly named native candidate; never fallback backends."""
    if not isinstance(candidate, dict):
        raise ValueError("Native candidate must be a dictionary")
    backend = candidate.get("backend")
    common = {"backend", "model", "device", "task", "pins", "timeout_seconds"}
    allowed = common | ({"beam_size"} if backend == "whisper.cpp" else set())
    if set(candidate) - allowed:
        raise ValueError(f"Unknown native candidate fields: {sorted(set(candidate)-allowed)}")
    options = {k: v for k, v in candidate.items() if k in {"device", "task", "pins", "timeout_seconds"}}
    if backend == "whisper.cpp":
        if "model" not in candidate:
            raise ValueError("Native Whisper candidate requires a declared model")
        return NativeWhisperAdapter(candidate["model"], beam_size=candidate.get("beam_size", 5), **options)
    if backend == "nemo":
        if candidate.get("model") != "parakeet":
            raise ValueError("Native NeMo candidate requires model='parakeet'")
        return NativeParakeetAdapter(**options)
    raise ValueError(f"Unsupported native backend: {backend!r}")
