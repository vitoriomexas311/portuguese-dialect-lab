"""Committed development-only native ASR queue; static preparation never loads models."""
from __future__ import annotations

import argparse
import collections
import fcntl
import hashlib
import importlib.metadata
import json
from pathlib import Path

from . import asr_study, cpp_runtime, nemo_runtime
from .benchmark import balanced_subset, benchmark_identity, validate_isolation
from .downstream import TRANSLATION_MODELS, _model_identity, normalize_transcript
from .io import digest, read_committed_json, read_jsonl, revision, utcnow, write_json
from .native_adapters import create_native_adapter

COHORTS = {
    "national": ".artifacts/data/benchmark.jsonl",
    "fine5": ".artifacts/data/benchmark-regional.jsonl",
}
SOURCE_FILES = ("asr_study.py", "cpp_runtime.py", "nemo_runtime.py", "native_adapters.py", "downstream.py", "benchmark.py", "native_quality_queue.py")
OPUS_REVISION = "e9ca9975e3972afd80732f08ce01d3a1339f47f8"
QUEUE_KINDS = {"development-only-native-ASR-baselines", "development-only-native-translation-pilot"}


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def sources():
    directory = Path(__file__).parent
    return {name: sha(directory / name) for name in SOURCE_FILES}


def versions():
    return {name: importlib.metadata.version(name) for name in
            ("numpy", "jiwer", "librosa", "soundfile", "transformers", "torch", "sacrebleu", "huggingface-hub")}


def selected(records):
    validate_isolation(records)
    rows = balanced_subset([r for r in records if r["split"] == "dev" and 3 <= r["duration"] <= 10], 50)
    if not rows:
        raise ValueError("No eligible development clips")
    if any(r.get("start", 0) != 0 or r.get("end") is not None for r in rows):
        raise ValueError("Native whole-file study cannot silently score segment references")
    if any(not isinstance(r.get("text"), str) or not normalize_transcript(r["text"]).split() for r in rows):
        raise ValueError("Every selected ASR reference must have normalized Portuguese words")
    return rows


def cohort_identity(manifest):
    records = read_jsonl(manifest)
    rows = selected(records)
    return {"manifest": str(manifest), "manifest_sha256": sha(manifest),
            "benchmark_identity": benchmark_identity(records),
            "study_identity": asr_study.study_identity(records),
            "evaluation_digest": digest([r["id"] for r in rows]), "clips": len(rows),
            "speakers": len({r["speaker_id"] for r in rows}),
            "per_label_clips": dict(collections.Counter(r["label"] for r in rows)),
            "per_label_speakers": {label: len({r["speaker_id"] for r in rows if r["label"] == label})
                                   for label in sorted({r["label"] for r in rows})},
            "audio_seconds": sum(r["duration"] for r in rows),
            "sampling": "dev only; whole 3–10 s clips; seed42 speaker round-robin; maximum50 per label"}


def candidate(backend, model):
    value = {"backend": backend, "model": model, "device": "metal"}
    if backend == "whisper.cpp":
        value["beam_size"] = 5
    adapter = create_native_adapter(value)  # Constructor validates hashes; starts no model process.
    try:
        identity = adapter.identity
        if identity["runtime"].get("source_tracked_changes"):
            raise ValueError("Native runtime source has tracked changes")
        pins = {k: identity[k] for k in ("model_id", "revision", "sha256", "source_revision")}
        return {"candidate": dict(value, pins=pins),
                "build": {k: identity["runtime"][k] for k in ("binary_sha256", "library_sha256")},
                "weight_license": identity["model"]["weight_license"],
                "quantization": identity["model"]["quantization"]}
    finally:
        adapter.close()


def prepare(output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("A queue is versioned; create a new plan instead of overwriting it")
    cohorts = {name: cohort_identity(path) for name, path in COHORTS.items()}
    candidates = {model: candidate(backend, model) for backend, model in (
        ("whisper.cpp", "small"), ("whisper.cpp", "medium"), ("whisper.cpp", "large-v3"), ("nemo", "parakeet"))}
    jobs = [{"id": f"{cohort}-{model}", "cohort": cohort, "candidate": model,
             "split": "dev", "condition": "generic", "task": "transcribe"}
            for model in candidates for cohort in cohorts]
    plan = {"schema_version": 1, "kind": "development-only-native-ASR-baselines",
            "created_at": utcnow(), "prepared_code_commit": revision(), "code_sources": sources(), "package_versions": versions(),
            "cohorts": cohorts, "candidates": candidates, "jobs": jobs,
            "execution": {"maximum_native_batch_seconds": 3600, "one_job_per_invocation": True,
                          "parallel_models": False, "native_threads": 4,
                          "automatic_downloads": False, "automatic_fallback": False},
            "selection_metric": "speaker_then_label_macro_normalized_wer",
            "secondary_metrics": ["corpus_normalized_wer", "corpus_normalized_cer", "raw_wer", "native_subprocess_seconds", "native_peak_rss_bytes"],
            "inference_run": False}
    write_json(output, plan)
    return plan


def prepare_translation(output, manifest):
    """Require a custodian-created 50-row dev view; never open the full study file."""
    if Path(output).exists():
        raise FileExistsError("Create a new versioned translation queue")
    records = read_jsonl(manifest)
    if len(records) != 50 or any(r.get("split") != "dev" for r in records):
        raise ValueError("Translation pilot requires exactly 50 dev-only rows, with no sealed-test rows")
    if any(not r.get("english_provenance") or not isinstance(r.get("english"), str) or not r["english"].strip() for r in records):
        raise ValueError("Translation pilot requires the verified human-reference provenance on every dev row")
    cohort = cohort_identity(manifest)
    if cohort["clips"] != 50:
        raise ValueError("All 50 dev-only translation clips must satisfy the aligned 3–10 s condition")
    candidates = {m: candidate("whisper.cpp", m) for m in ("medium", "large-v3")}
    mt = _model_identity(TRANSLATION_MODELS["opusmt"], OPUS_REVISION)
    if mt["revision"] != OPUS_REVISION:
        raise ValueError("Translation checkpoint differs from its immutable planned revision")
    jobs = [{"id": f"covost-dev-{model}-{route}", "cohort": "covost-dev", "candidate": model,
             "split": "dev", "condition": "generic", "task": "transcribe" if route == "cascade" else "translate",
             "translator": "opusmt" if route == "cascade" else None}
            for model in candidates for route in ("cascade", "direct")]
    plan = {"schema_version": 1, "kind": "development-only-native-translation-pilot",
            "created_at": utcnow(), "prepared_code_commit": revision(), "code_sources": sources(), "package_versions": versions(),
            "cohorts": {"covost-dev": cohort}, "candidates": candidates, "jobs": jobs,
            "translation_identity": mt, "selection_metric": "chrf_plus_plus",
            "secondary_metrics": ["sacrebleu", "wall_seconds"], "inference_run": False,
            "execution": {"maximum_native_batch_seconds": 3600, "one_job_per_invocation": True,
                          "parallel_models": False, "native_threads": 4, "automatic_native_downloads": False,
                          "automatic_fallback": False,
                          "translation_weights": "pinned immutable revision; load only after native process exit and compute allocation"}}
    write_json(output, plan)
    return plan


def check_candidate(declared):
    specification = declared["candidate"]
    actual = candidate(specification["backend"], specification["model"])
    if actual != declared:
        raise ValueError("Native model/source/binary/library/decoding pins differ from the committed queue")
    return specification


def verify_audio(manifest):
    import soundfile as sf
    for row in selected(read_jsonl(manifest)):
        if not row.get("audio_sha256") or sha(row["path"]) != row["audio_sha256"]:
            raise ValueError("Selected audio differs from the committed canonical checksum")
        if abs(sf.info(row["path"]).duration - row["duration"]) > 0.03:
            raise ValueError("Selected whole-file duration differs from its aligned reference record")


def validate_result(result, plan, job):
    spec = plan["candidates"][job["candidate"]]
    expected = spec["candidate"]
    cohort = plan["cohorts"][job["cohort"]]
    if result.get("status") != "completed":
        raise ValueError("ASR study did not complete; preserve its original failure evidence")
    for key in ("benchmark_identity", "study_identity", "evaluation_digest", "clips"):
        if result.get(key) != cohort[key]:
            raise ValueError(f"ASR study cohort changed: {key}")
    native = result.get("native", [])
    if len(native) != 1:
        raise ValueError("A generic baseline requires exactly one independent native batch")
    for batch in native:
        if (batch.get("status") != "completed" or batch.get("process_exit_code") != 0
                or batch.get("metal_acceleration_claim") is not True
                or batch.get("device_requested") != "metal"):
            raise ValueError("Completed native Metal execution was not proved; fallback is forbidden")
        actual = {"model_id": batch["model"]["model_id"], "revision": batch["model"]["revision"],
                  "sha256": batch["model"]["sha256"],
                  "source_revision": batch["runtime"]["source_revision" if expected["backend"] == "whisper.cpp" else "revision"]}
        build = {k: batch["runtime"][k] for k in ("binary_sha256", "library_sha256")}
        if actual != expected["pins"] or build != spec["build"]:
            raise ValueError("Actual native execution identity differs from the committed queue")
    if job["task"] == "transcribe" and result.get("asr_metrics", {}).get("status") != "measured":
        raise ValueError("ASR study supplied no reference-backed metrics")
    if plan["kind"] == "development-only-native-translation-pilot":
        mt = result.get("translation_identity")
        if job.get("translator") and mt != plan["translation_identity"]:
            raise ValueError("Actual text translation model differs from the planned checkpoint")
        if result.get("human_english_provenance_enabled") is not True or "chrf_plus_plus" not in result.get("translation_metrics", {}):
            raise ValueError("Translation study supplied no verified-human-reference English scores")


def execute(plan_file, job_id):
    plan = read_committed_json(plan_file)
    if plan.get("kind") not in QUEUE_KINDS or plan.get("code_sources") != sources():
        raise ValueError("Queue kind or source identities differ; prepare a new version explicitly")
    if plan.get("package_versions") != versions():
        raise ValueError("Scientific/runtime package versions differ from the committed queue")
    matches = [j for j in plan.get("jobs", []) if j["id"] == job_id]
    if len(matches) != 1:
        raise ValueError("Require exactly one declared job ID")
    job = matches[0]
    if job.get("split") != "dev" or job.get("condition") != "generic" or job.get("task") not in {"transcribe", "translate"}:
        raise ValueError("This queue executes predeclared generic development studies only")
    if plan["kind"] == "development-only-native-ASR-baselines" and (job["task"] != "transcribe" or job.get("translator")):
        raise ValueError("ASR baseline queue cannot silently change task or add translation")
    cohort = plan["cohorts"][job["cohort"]]
    if cohort_identity(cohort["manifest"]) != cohort:
        raise ValueError("Canonical manifest/sampling/reference identity differs from the committed queue")
    spec = check_candidate(plan["candidates"][job["candidate"]])
    verify_audio(cohort["manifest"])
    lock = Path(".artifacts/native-quality-queue.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("A native quality queue job already holds its exclusive local lock") from exc
        stamp = utcnow().replace(":", "").replace("-", "").replace(".", "")
        envelope = Path("results/asr-queue") / f"{job_id}-{stamp}.json"
        report = {"status": "running", "job_id": job_id, "queue_digest": digest(plan),
                  "code_commit": revision(), "created_at": utcnow(), "plan": str(plan_file),
                  "model_inference_requested": True}
        write_json(envelope, report)
        try:
            kwargs = dict(model=spec["model"], backend=spec["backend"], split="dev", condition="generic",
                          task=job["task"], limit_per_label=50)
            if job.get("translator"):
                kwargs.update(translator=job["translator"], translator_revision=plan["translation_identity"]["revision"])
            if spec["backend"] == "whisper.cpp":
                kwargs["beam_size"] = spec["beam_size"]
            result = asr_study.run(cohort["manifest"], **kwargs)
            validate_result(result, plan, job)
            report.update(status="completed", asr_run_id=result["run_id"],
                          asr_evidence=f"results/asr/{result['run_id']}.json")
        except Exception as exc:
            report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
            write_json(envelope, report)
            raise
        write_json(envelope, report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="Hash metadata/files only; no model process or neural load")
    prep.add_argument("output")
    mt = sub.add_parser("prepare-translation", help="Prepare pinned provisional MT/direct-ST candidates from the private dev-only 50 view")
    mt.add_argument("output"); mt.add_argument("manifest")
    run = sub.add_parser("run", help="Execute one committed development job after compute allocation")
    run.add_argument("plan"); run.add_argument("job_id")
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.output)
    elif args.command == "prepare-translation":
        result = prepare_translation(args.output, args.manifest)
    else:
        result = execute(args.plan, args.job_id)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
