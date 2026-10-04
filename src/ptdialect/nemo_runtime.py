"""Pinned native Parakeet ASR baseline, separate from all Whisper candidates."""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import time
from pathlib import Path

from . import cpp_runtime
from .cpp_runtime import _sha, _prepare_audio, _run_native

SOURCE_REVISION = "e790e463b2913cff9f989a3df224c587f14b4c5c"
LLAMA_REVISION = "bd4f514db14d87fded667787a7a963bfbaa98e89"
SENTENCEPIECE_REVISION = "31646a467d2051eb904e0b45de3a73e91fe1c1e3"
MODEL_ID = "nvidia/parakeet-tdt-0.6b-v3"
MODEL_REVISION = "541d1f99c6b0c3cd0b11a95167540bb8edefd82b"
MODEL_FILENAME = "parakeet-tdt-0.6b-v3.q8_0.gguf"
MODEL_SHA256 = "e3880d0aaaaf2c308ea2c35016b2b895c423eb3fda924c1b463d1c19b7f4d32e"


def metal_backend_proof(logs: str) -> tuple[bool, list[str]]:
    """Accept verbose backend init or the source-derived ASR engine summary."""
    initialized = bool(re.search(r"Using GPU backend:\s*(?:MTL\d+|Metal)\b", logs, re.I))
    summary = bool(re.search(r"(?m)^\[asr\]\s+model=\S+\s+head=\S+\s+backend=(?:MTL\d+|Metal)\b", logs))
    evidence = [line for line in logs.splitlines()
                if "Using GPU backend" in line or "GPU name" in line or
                (line.startswith("[asr] model=") and " backend=" in line)]
    return initialized or summary, evidence[:15]


def model_identity(path: str | Path) -> dict:
    path = Path(path).resolve()
    if not path.is_file() or _sha(path) != MODEL_SHA256:
        raise ValueError("Require the staged, hash-verified official Parakeet Q8_0 GGUF")
    return {"model_id": MODEL_ID, "revision": MODEL_REVISION, "filename": MODEL_FILENAME,
            "sha256": MODEL_SHA256, "bytes": path.stat().st_size, "path": str(path),
            "architecture": "FastConformer-TDT", "quantization": "Q8_0 official GGUF",
            "weight_license": "CC-BY-4.0", "language_note": "Portuguese supported; publisher notes European Portuguese training"}


def build_identity(binary: str | Path) -> dict:
    binary = Path(binary).resolve()
    if not binary.is_file():
        raise FileNotFoundError("Build the pinned NeMo-Speech.cpp CLI first")
    source = binary.parents[3]
    def rev(path):
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    revision = rev(source)
    llama = rev(source / "llama.cpp")
    sentencepiece = rev(source / ".deps/sentencepiece-build/source")
    if (revision, llama, sentencepiece) != (SOURCE_REVISION, LLAMA_REVISION, SENTENCEPIECE_REVISION):
        raise ValueError("Native runtime/dependency source revisions differ from the audited build")
    settings = {}
    for line in (binary.parents[1] / "CMakeCache.txt").read_text().splitlines():
        if not line or line.startswith(("#", "//")) or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.split(":", 1)[0]
        if key.startswith("NEMO_SPEECH_BUILD_") or key in {"CMAKE_BUILD_TYPE", "GGML_METAL", "GGML_BLAS",
                                                           "GGML_METAL_EMBED_LIBRARY", "NEMO_SPEECH_GGML_PATCHED",
                                                           "CMAKE_OSX_DEPLOYMENT_TARGET"}:
            settings[key] = value
    return {"repository": "https://github.com/NVIDIA/NeMo-Speech.cpp", "revision": revision,
            "llama_revision": llama, "sentencepiece_revision": sentencepiece,
            "binary": str(binary), "binary_sha256": _sha(binary),
            "library_sha256": {p.name: _sha(p) for p in sorted(binary.parent.glob("*.dylib"))},
            "source_tracked_changes": subprocess.check_output(["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"], text=True).strip(),
            "cmake_settings": settings, "runtime_license": "Apache-2.0 with separately retained third-party terms"}


def transcribe_batch(audio_paths: list[str | Path], output_dir: str | Path, *,
                     binary: str | Path = ".artifacts/tools/NeMo-Speech.cpp/build/metal-asr/bin/nemo-speech",
                     model_path: str | Path = ".artifacts/models/parakeet/parakeet-tdt-0.6b-v3.q8_0.gguf",
                     device: str = "metal", threads: int = 4, timeout_seconds: int = 3600) -> dict:
    """One native model for serial independent offline files; never auto-download."""
    if not audio_paths or device not in {"metal", "cpu"} or not 1 <= threads <= 8 or timeout_seconds <= 0:
        raise ValueError("Require audio paths and an explicit supported compute budget")
    overrides = sorted(name for name in os.environ if name.startswith(("NEMO_SPEECH_", "GGML_")))
    if overrides:
        raise ValueError(f"Clear undeclared native configuration overrides before this baseline: {overrides}")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "report.json").exists():
        raise FileExistsError("Use a fresh Parakeet evidence directory")
    runtime, model = build_identity(binary), model_identity(model_path)
    if device == "metal" and runtime["cmake_settings"].get("GGML_METAL") != "ON":
        raise ValueError("Metal requested from a build without the Metal backend")
    inputs, predictions = output / "inputs", output / "predictions"
    inputs.mkdir(exist_ok=True)
    files = []
    for i, source in enumerate(audio_paths):
        source = Path(source).resolve()
        name = f"input-{i:04d}"
        pcm = inputs / f"{name}.wav"
        duration = _prepare_audio(source, pcm)
        files.append({"index": i, "duration": duration, "audio_sha256": _sha(source),
                      "pcm16_sha256": _sha(pcm), "prediction_path": str(predictions / f"{name}.json")})
    args = [runtime["binary"], "--verbose", "transcribe", str(inputs.resolve()),
            "--model", model["path"], "--device", device, "--concurrency", "1",
            "--format", "json", "--output-dir", str(predictions.resolve()),
            "--asr.backend.threads", str(threads), "--no-warmup", "--no-batching", "--verbatim"]
    use_time = platform.system() == "Darwin" and Path("/usr/bin/time").is_file()
    command = ["/usr/bin/time", "-l", *args] if use_time else args
    report = {"status": "running", "candidate": f"NeMo-Speech.cpp/parakeet-tdt-v3/Q8_0/{device}",
              "runtime": runtime, "model": model, "device_requested": device,
              "decode": {"offline": True, "concurrency": 1, "warmup": False, "batching": False,
                         "verbatim": True, "language": "model automatic; no dialect prompt",
                         "threads": threads, "vad": False, "external_pnc": False, "nmt": False,
                         "file_state_isolation": "new OfflineRunner and RecognitionStream for each recognize call"},
              "preprocessing": "full audio converted to mono16k PCM16 by the explicit shared native-candidate preprocessor",
              "preprocessor_module_sha256": _sha(Path(cpp_runtime.__file__)),
              "implementation_sha256": _sha(Path(__file__)), "files": files,
              "timing_scope": "one native process including model load and all inference; preprocessing/hash checks excluded"}
    destination = output / "report.json"
    destination.write_text(json.dumps(report, indent=2) + "\n")
    started = time.monotonic()
    try:
        with (output / "native.stdout.log").open("w") as stdout, (output / "native.stderr.log").open("w") as stderr:
            code = _run_native(command, stdout, stderr, timeout_seconds)
        report["process_exit_code"] = code
        logs = (output / "native.stderr.log").read_text(errors="replace")
        peak = re.search(r"(\d+)\s+maximum resident set size", logs) if use_time else None
        report["native_peak_rss_bytes"] = int(peak.group(1)) if peak else None
        report["native_peak_rss_scope"] = "macOS time-l native process; not isolated GPU allocation" if use_time else "unmeasured"
        selected, proof = metal_backend_proof(logs)
        report["metal_backend_selected"] = selected
        report["metal_backend_log_evidence"] = proof
        report["metal_backend_proof_source"] = "ASR summary uses actual non-null GPU backend handle in pinned src/asr/recognizer.cpp lines233-236; verbose backend init is also accepted"
        complete = []
        for item in files:
            path = Path(item["prediction_path"])
            if path.exists():
                native = json.loads(path.read_text())
                if not isinstance(native.get("text"), str):
                    raise ValueError("Unexpected native Parakeet JSON output schema")
                complete.append(dict(item, text=native["text"], words=native.get("words", []),
                                     languages=native.get("languages", [])))
        report["predictions"] = complete
        report["status"] = "completed" if code == 0 and len(complete) == len(files) else "failed"
        if report["status"] == "failed":
            report["error"] = "Native process failed or omitted requested files; see local stderr"
    except subprocess.TimeoutExpired:
        report.update(status="timed_out", error="Native job exceeded explicit time budget; process group terminated")
    except Exception as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
    report["subprocess_wall_seconds"] = time.monotonic() - started
    report["audio_seconds"] = sum(r["duration"] for r in files)
    report["batch_real_time_factor"] = report["subprocess_wall_seconds"] / report["audio_seconds"]
    report["metal_acceleration_claim"] = device == "metal" and report["status"] == "completed" and report.get("metal_backend_selected", False)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--binary", type=Path, default=Path(".artifacts/tools/NeMo-Speech.cpp/build/metal-asr/bin/nemo-speech"))
    parser.add_argument("--model", type=Path, default=Path(".artifacts/models/parakeet/parakeet-tdt-0.6b-v3.q8_0.gguf"))
    parser.add_argument("--device", choices=["metal", "cpu"], default="metal")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--timeout-seconds", type=int, default=3600)
    args = parser.parse_args()
    result = transcribe_batch(args.audio, args.output, binary=args.binary, model_path=args.model,
                              device=args.device, threads=args.threads, timeout_seconds=args.timeout_seconds)
    print(json.dumps(result, indent=2))
    if result["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
