"""Explicit whisper.cpp runtime candidate; never a silent training-backend switch."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import signal
import subprocess
import time
from pathlib import Path

import numpy as np

SOURCE_REVISION = "197887742188b0ca0368e350b6815e57a80e1375"
MODEL_REPO = "ggerganov/whisper.cpp"
MODEL_REVISION = "5359861c739e955e79d9a303bcbc70fb988958b1"
MODEL_HASHES = {
    "small": "1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b",
    "medium": "6c14d5adee5f86394037b4e4e8b59f1673b6cee10e3cf0b11bbdbee79c156208",
    "medium-q5_0": "19fea4b380c3a618ec4723c3eef2eb785ffba0d0538cf43f8f235e7b3b34220f",
    "large-v3": "64d182b440b98d5203c4f9bd541544d84c605196c4f7b845dfa11fb23594d1e2",
    "large-v3-q5_0": "d75795ecff3f83b5faa89d1900604ad8c780abd5739fae406de19f23ecd98ad1",
    "large-v3-turbo": "1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69",
}


def _sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def model_identity(name: str, model_dir: str | Path, *, download: bool = False) -> dict:
    """Use the model maintainer's pinned conversion and verify complete bytes."""
    if name not in MODEL_HASHES:
        raise ValueError(f"Unsupported Portuguese model variant: {name}")
    filename = f"ggml-{name}.bin"
    directory = Path(model_dir)
    path = directory / filename
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Download the audited {name} model explicitly before inference")
        from huggingface_hub import hf_hub_download
        directory.mkdir(parents=True, exist_ok=True)
        path = Path(hf_hub_download(MODEL_REPO, filename, revision=MODEL_REVISION, local_dir=directory))
    actual = _sha(path)
    if actual != MODEL_HASHES[name]:
        raise ValueError(f"Whisper.cpp model hash mismatch: {name}")
    return {"name": name, "model_id": MODEL_REPO, "revision": MODEL_REVISION,
            "filename": filename, "sha256": actual, "bytes": path.stat().st_size,
            "path": str(path.resolve()), "weight_license": "MIT (maintainer conversion repository)",
            "quantization": "q5_0" if name.endswith("-q5_0") else "unquantized ggml conversion"}


def build_identity(binary: str | Path) -> dict:
    binary = Path(binary).resolve()
    if not binary.is_file():
        raise FileNotFoundError("Build the pinned whisper-cli first")
    source = binary.parents[2]
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != SOURCE_REVISION:
        raise ValueError("Whisper.cpp source revision differs from audited runtime")
    cache = source / "build/CMakeCache.txt"
    settings = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            if not line or line.startswith(("#", "//")) or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.split(":", 1)[0]
            if key in {"CMAKE_BUILD_TYPE", "CMAKE_CXX_COMPILER", "CMAKE_OSX_DEPLOYMENT_TARGET",
                       "GGML_METAL", "GGML_METAL_EMBED_LIBRARY", "GGML_BLAS", "WHISPER_COREML",
                       "WHISPER_BUILD_TESTS", "WHISPER_BUILD_SERVER", "WHISPER_CURL"}:
                settings[key] = value
    libraries = {p.name: _sha(p) for p in sorted(binary.parent.glob("*.dylib"))}
    return {"source_repository": "https://github.com/ggml-org/whisper.cpp", "source_revision": revision,
            "source_tracked_changes": subprocess.check_output(["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"], text=True).strip(),
            "binary_sha256": _sha(binary), "binary": str(binary), "library_sha256": libraries,
            "cmake_settings": settings, "runtime_license": "MIT", "gpu_runtime_status": "requires actual inference validation"}


def _prepare_audio(source: Path, destination: Path) -> float:
    """Stream full-file audio into explicit mono16k PCM16 input for native CLI."""
    import librosa
    import soundfile as sf
    with sf.SoundFile(source) as audio, sf.SoundFile(destination, "w", samplerate=16000, channels=1,
                                                   subtype="PCM_16", format="WAV") as out:
        rate = audio.samplerate
        decoded_frames = 0
        while True:
            frames = audio.read(frames=rate * 30, dtype="float32", always_2d=True)
            if frames.shape[0] == 0:
                break  # Compressed files can advertise more frames than they decode.
            decoded_frames += frames.shape[0]
            y = frames.mean(axis=1)
            if not np.isfinite(y).all():
                raise ValueError("Non-finite input audio")
            if rate != 16000:
                y = librosa.resample(y, orig_sr=rate, target_sr=16000)
            out.write(y)
        if decoded_frames == 0:
            raise ValueError("Empty decoded input audio")
    return decoded_frames / rate


def _run_native(command: list[str], stdout, stderr, timeout: int) -> int:
    """Keep timeout cleanup scoped to this native process group, including time(1)."""
    process = subprocess.Popen(command, stdout=stdout, stderr=stderr, start_new_session=True)
    try:
        return process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        raise


def transcribe_batch(audio_paths: list[str | Path], output_dir: str | Path, *, model_name: str = "small",
                     model_dir: str | Path = ".artifacts/models/whisper.cpp",
                     binary: str | Path = ".artifacts/tools/whisper.cpp/build/bin/whisper-cli",
                     device: str = "metal", task: str = "transcribe", threads: int = 4,
                     beam_size: int = 5, prompt: str | None = None, timeout_seconds: int = 3600) -> dict:
    """One native model context for a batch; explicit outputs retain partial failure.

    No model is downloaded implicitly. Output transcript text stays local. Native
    GPU stderr evidence is required before labeling a run Metal-accelerated.
    """
    if not audio_paths or device not in {"metal", "cpu"} or task not in {"transcribe", "translate"}:
        raise ValueError("Require audio paths, a supported device and a valid speech task")
    if task == "translate" and "turbo" in model_name:
        raise ValueError("Turbo is not trained for direct speech translation")
    if not 1 <= threads <= 8 or not 1 <= beam_size <= 10 or timeout_seconds <= 0:
        raise ValueError("Unsupported CPU/decode/time budget")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "report.json").exists():
        raise FileExistsError("Choose a fresh native-runtime evidence directory")
    runtime, model = build_identity(binary), model_identity(model_name, model_dir)
    if device == "metal" and runtime["cmake_settings"].get("GGML_METAL") != "ON":
        raise ValueError("Requested Metal but this audited build disabled Metal")
    arguments = [runtime["binary"], "-m", model["path"], "-l", "pt", "-t", str(threads), "-p", "1",
                 "-bs", str(beam_size), "-bo", str(beam_size), "-tp", "0", "-tpi", "0", "-nf", "-oj"]
    if device == "cpu":
        arguments.append("-ng")
    if task == "translate":
        arguments.append("-tr")
    if prompt:
        arguments.extend(["--prompt", prompt])
    files = []
    for i, source in enumerate(audio_paths):
        source = Path(source).resolve()
        pcm = output / f"input-{i:04d}.wav"
        seconds = _prepare_audio(source, pcm)
        basename = output / f"prediction-{i:04d}"
        arguments.extend(["-f", str(pcm.resolve()), "-of", str(basename.resolve())])
        files.append({"index": i, "audio_sha256": _sha(source), "pcm16_sha256": _sha(pcm),
                      "duration": seconds, "prediction_path": str(basename) + ".json"})
    report = {"status": "running", "candidate": f"whisper.cpp/{model_name}/{device}/beam{beam_size}",
              "runtime": runtime, "model": model, "task": task, "device_requested": device,
              "decode": {"language": "pt", "beam_size": beam_size, "best_of": beam_size,
                         "temperature": 0, "fallback": False, "threads": threads, "processors": 1,
                         "no_context": True,
                         "no_context_provenance": "pinned whisper.cpp src/whisper.cpp default params line6107=true; whisper_full line7095 clears state; CLI does not override"},
              "preprocessing": "full audio, mean channels, librosa16k resampling, PCM16 conversion; no VAD",
              "files": files, "native_log": str(output / "native.stderr.log"),
              "timing_scope": "single subprocess including model loading and all batch inference; preprocessing/hash checks excluded",
              "implementation_sha256": _sha(Path(__file__))}
    measure_rss = platform.system() == "Darwin" and Path("/usr/bin/time").is_file()
    command = ["/usr/bin/time", "-l", *arguments] if measure_rss else arguments
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    started = time.monotonic()
    try:
        with (output / "native.stdout.log").open("w") as stdout, (output / "native.stderr.log").open("w") as stderr:
            exit_code = _run_native(command, stdout, stderr, timeout_seconds)
        report["process_exit_code"] = exit_code
        stderr_text = (output / "native.stderr.log").read_text(errors="replace")
        peak = re.search(r"(\d+)\s+maximum resident set size", stderr_text) if measure_rss else None
        report["native_peak_rss_bytes"] = int(peak.group(1)) if peak else None
        report["native_peak_rss_scope"] = "macOS time -l CLI subprocess; not Python host or isolated GPU memory" if measure_rss else "unmeasured"
        report["metal_backend_log_evidence"] = [line.strip() for line in stderr_text.splitlines()
                                                  if (("metal" in line.lower() and any(x in line.lower() for x in ("gpu", "device", "buffer", "using", "backend")))
                                                      or "whisper_backend_init_gpu: using MTL" in line)][:20]
        report["metal_backend_selected"] = bool(re.search(r"whisper_backend_init_gpu:\s+using\s+MTL\d+\s+backend", stderr_text))
        completed = []
        for entry in files:
            path = Path(entry["prediction_path"])
            if path.exists():
                native = json.loads(path.read_text())
                segments = native.get("transcription")
                if not isinstance(segments, list):
                    raise ValueError("Unexpected native JSON transcription schema")
                completed.append(dict(entry, text="".join(s["text"] for s in segments).strip(),
                                      segments=segments, native_model=native.get("model")))
        report["predictions"] = completed
        report["status"] = "completed" if exit_code == 0 and len(completed) == len(files) else "failed"
        if report["status"] != "completed":
            report["error"] = "Native process failed or omitted requested prediction files; see local stderr"
    except subprocess.TimeoutExpired:
        report.update(status="timed_out", error="Native process exceeded its explicit time budget")
    except Exception as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
    report["subprocess_wall_seconds"] = time.monotonic() - started
    report["audio_seconds"] = sum(entry["duration"] for entry in files)
    report["batch_real_time_factor"] = report["subprocess_wall_seconds"] / report["audio_seconds"]
    report["metal_acceleration_claim"] = device == "metal" and report["status"] == "completed" and report.get("metal_backend_selected", False)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    download = sub.add_parser("download-model")
    download.add_argument("name", choices=MODEL_HASHES)
    download.add_argument("--model-dir", type=Path, default=Path(".artifacts/models/whisper.cpp"))
    audit = sub.add_parser("audit-build")
    audit.add_argument("--binary", type=Path, default=Path(".artifacts/tools/whisper.cpp/build/bin/whisper-cli"))
    speech = sub.add_parser("transcribe")
    speech.add_argument("audio", nargs="+", type=Path)
    speech.add_argument("--output", required=True, type=Path)
    speech.add_argument("--model", choices=MODEL_HASHES, default="small")
    speech.add_argument("--model-dir", type=Path, default=Path(".artifacts/models/whisper.cpp"))
    speech.add_argument("--binary", type=Path, default=Path(".artifacts/tools/whisper.cpp/build/bin/whisper-cli"))
    speech.add_argument("--device", choices=["metal", "cpu"], default="metal")
    speech.add_argument("--task", choices=["transcribe", "translate"], default="transcribe")
    speech.add_argument("--beam-size", type=int, default=5)
    speech.add_argument("--threads", type=int, default=4)
    speech.add_argument("--timeout-seconds", type=int, default=3600)
    args = parser.parse_args()
    if args.action == "download-model":
        result = model_identity(args.name, args.model_dir, download=True)
    elif args.action == "audit-build":
        result = build_identity(args.binary)
    else:
        result = transcribe_batch(args.audio, args.output, model_name=args.model, model_dir=args.model_dir,
                                  binary=args.binary, device=args.device, task=args.task,
                                  beam_size=args.beam_size, threads=args.threads, timeout_seconds=args.timeout_seconds)
    print(json.dumps(result, indent=2))
    if result.get("status") in {"failed", "timed_out"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
