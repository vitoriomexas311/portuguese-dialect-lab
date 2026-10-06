"""Offline/pinned genuine D31 CPU resource gate; never runs without allocation."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
from unittest.mock import patch

from .io import digest, read_jsonl, revision, utcnow, write_json

REPO = "speechbrain/spkrec-ecapa-voxceleb"
PIN = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
FEATURE_SHA = "15b0d3e909af135d144960b0c6c468312785bd758d28846baae04fae2d1ec9ae"
MEMORY_LIMIT = 10 * 1024**3
OPTIONAL = {"speechbrain": "1.1.2", "torchaudio": "2.11.1", "HyperPyYAML": "1.2.3",
            "ruamel.yaml": "0.18.17", "ruamel.yaml.clib": "0.2.15"}
NATIONAL = {"benchmark_identity": "ea2045fc66ba4107faaaff6a95a124950a110031d62fde17cc8b3bce37156f98",
            "training_digest": "b934b36c4bee6deb5f65c861c2cf949e14d0386c685084984268b0f140a3d564",
            "evaluation_digest": "b3fbaa6d7e91742be5f47d5ec271e957375c30637f766cb3a52014bbdc1bb2fa"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""): h.update(chunk)
    return h.hexdigest()


def require_allocation(allocated_cpu, allocation_tag):
    if not allocated_cpu or not isinstance(allocation_tag, str) or not allocation_tag.strip():
        raise ValueError("Separate coordinator CPU allocation, --allocated-cpu and nonempty allocation tag required")


def cohort_rows(mode):
    from .benchmark import balanced_subset, benchmark_identity, summary, validate_isolation
    from .open_set import EXPECTED
    from .runner import labeled_pool_split
    if mode not in {"fine", "national"}: raise ValueError("Only frozen fine/national development cohorts supported")
    manifest = ".artifacts/data/benchmark-regional.jsonl" if mode == "fine" else ".artifacts/data/benchmark.jsonl"
    records = read_jsonl(manifest); validate_isolation(records)
    eligibility = summary(records)
    if mode == "fine":
        labels = sorted(label for label, value in eligibility.items() if
                        value["splits"]["train"]["speakers"] >= 2 and value["splits"]["dev"]["speakers"] >= 2)
    else:
        labels = sorted(label for label, value in eligibility.items() if value["primary_eligible"])
    train = balanced_subset([r for r in records if r["split"] == "train" and r["label"] in labels], 150, seed=42)
    dev = balanced_subset([r for r in records if r["split"] == "dev" and r["label"] in labels], 50, seed=42)
    labeled, pool = labeled_pool_split(train, .8, 42)
    observed = {"benchmark_identity": benchmark_identity(records), "training_digest": digest([r["id"] for r in labeled]),
                "evaluation_digest": digest([r["id"] for r in dev])}
    if observed != (EXPECTED if mode == "fine" else NATIONAL):
        raise ValueError("D31 fixed development cohort/digests differ from preregistration")
    expected_counts = (327, 89, 142) if mode == "fine" else (236, 64, 79)
    if (len(labeled), len(pool), len(dev)) != expected_counts: raise ValueError("D31 fixed cohort counts changed")
    return manifest, labeled, pool, dev, observed


def smoke_rows():
    _, labeled, _, _, _ = cohort_rows("national")
    selected = []
    for label in sorted({r["label"] for r in labeled}):
        candidates = [r for r in labeled if r["label"] == label and r["duration"] >= 3]
        selected.append(sorted(candidates, key=lambda r: (-min(r["duration"], 10), r["id"]))[0])
    if len(selected) != 2 or len({r["speaker_id"] for r in selected}) != 2 or any(r["split"] != "train" for r in selected):
        raise ValueError("Smoke requires two distinct-group labeled training clips")
    return selected


def verify_cached_files(stage, resolver):
    """Resolver is local-only; reject pinned/default-main revision disagreement."""
    if stage["repo"] != REPO or stage["revision"] != PIN: raise ValueError("ECAPA model metadata pin mismatch")
    checks = []
    for row in stage["files"]:
        for ref in (PIN, "main"):
            path = Path(resolver(row["file"], ref))
            if path.parent.name != PIN or path.stat().st_size != row["bytes"] or sha(path) != row["sha256"]:
                raise ValueError("Offline ECAPA cached file/ref/hash mismatch: " + row["file"])
        checks.append({"file": row["file"], "bytes": row["bytes"], "sha256": row["sha256"], "pin_and_main_verified": True})
    return checks


@contextmanager
def pinned_cpu():
    from . import features
    old_pins, old_seconds = dict(features.MODEL_REVISIONS), features.MAX_SECONDS
    try:
        features.MODEL_REVISIONS[REPO] = PIN; features.MAX_SECONDS = 10
        yield
    finally:
        features.MODEL_REVISIONS.clear(); features.MODEL_REVISIONS.update(old_pins); features.MAX_SECONDS = old_seconds


def expected_identity():
    """Probe the real scoped dispatcher hook, without extraction/model loading."""
    from . import features, feature_dispatch
    with pinned_cpu(), patch.object(features, "build_features", side_effect=lambda *a, **k: features._identity("ecapa")):
        identity = feature_dispatch.build_features([], "ecapa", Path(".artifacts/features"))
    if (identity["implementation_sha256"] != FEATURE_SHA or identity["model_id"] != REPO or identity["revision"] != PIN
            or identity["device"] != "cpu" or identity["max_seconds"] != 10
            or identity.get("optional_versions") != {"speechbrain": "1.1.2", "torchaudio": "2.11.1"}
            or not identity.get("feature_dispatch_sha256")):
        raise ValueError("D31 frozen/optional dispatcher feature identity mismatch")
    return identity


def preflight():
    if (os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1"
            or os.environ.get("PTDIALECT_DEVICE") != "cpu" or os.environ.get("CUDA_VISIBLE_DEVICES") != ""):
        raise ValueError("Explicit HF/Transformers offline, CPU and hidden CUDA environment required")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        if os.environ.get(name) != "1": raise ValueError("One BLAS/OpenMP environment thread required: " + name)
    constraints = Path("configs/ecapa-existing-package-constraints.txt")
    if sha(constraints) != "c7a52bf9aa32fe8055d7d7f05842a0b0454802f1995599a15003d6de8540d23a":
        raise ValueError("Original core constraints changed")
    versions = {}
    for line in constraints.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            name, version = line.split("=="); actual = metadata.version(name)
            if actual != version: raise ValueError("Existing core package changed: " + name)
            versions[name] = actual
    for name, expected in OPTIONAL.items():
        if metadata.version(name) != expected: raise ValueError("Optional ECAPA package changed: " + name)
    audit_path = Path("results/infrastructure/ecapa-feasibility.json")
    stage = json.loads(audit_path.read_text())["model_stage"]
    from huggingface_hub import constants, hf_hub_download, snapshot_download
    if not constants.HF_HUB_OFFLINE: raise ValueError("HF module was imported before offline mode took effect")
    snapshot = Path(snapshot_download(REPO, revision=PIN, local_files_only=True))
    if snapshot.name != PIN: raise ValueError("Local snapshot is not the immutable ECAPA revision")
    checks = verify_cached_files(stage, lambda filename, ref: hf_hub_download(REPO, filename, revision=ref, local_files_only=True))
    identity = expected_identity()
    cohorts = {}
    for mode in ("fine", "national"):
        _, labeled, pool, dev, fixed = cohort_rows(mode)
        rows = labeled + pool + dev
        cohorts[mode] = {**fixed, "labeled_training_clips": len(labeled), "unused_pool_extracted_clips": len(pool),
                         "dev_clips": len(dev), "feature_rows": len(rows),
                         "cropped_manifest_audio_seconds": sum(min(10, r["duration"]) for r in rows)}
    return {"core_versions": versions, "optional_versions": OPTIONAL, "model_repo": REPO, "model_revision": PIN,
            "model_files_verified": checks, "metadata_evidence_sha256": sha(audit_path), "feature_identity": identity,
            "offline": True, "device": "cpu", "cohorts": cohorts,
            "model_loaded_by_preflight": False, "inference_executed_by_preflight": False}


def native_peak():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def process_tree_rss(pid):
    output = subprocess.check_output(["ps", "-axo", "pid=,ppid=,rss="], text=True)
    table = [tuple(map(int, line.split())) for line in output.splitlines() if len(line.split()) == 3]
    descendants = {pid}
    while True:
        grown = descendants | {child for child, parent, rss in table if parent in descendants}
        if grown == descendants: break
        descendants = grown
    return sum(rss * 1024 for child, parent, rss in table if child in descendants)


def supervise(command, log_path, timeout, memory_limit=MEMORY_LIMIT):
    """External guard; terminate child group even if the RSS monitor fails."""
    if timeout <= 0 or memory_limit <= 0: raise ValueError("Positive watchdog limits required")
    start = time.monotonic(); peak = 0; reason = None
    with Path(log_path).open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        def stop():
            try: os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError: pass
            try: process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try: os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError: pass
                process.wait()
        try:
            while process.poll() is None:
                peak = max(peak, process_tree_rss(process.pid))
                if time.monotonic() - start >= timeout: reason = "timed_out"
                elif peak >= memory_limit: reason = "failed_memory_guard"
                if reason:
                    stop(); break
                time.sleep(.2)
        finally:
            if process.poll() is None: stop()
    return {"exit_code": process.returncode, "guard_status": reason or ("completed" if process.returncode == 0 else "failed"),
            "sampled_descendant_peak_rss_bytes": peak, "watchdog_seconds": time.monotonic() - start,
            "timeout_seconds": timeout, "memory_limit_bytes": memory_limit, "sampling_interval_seconds": .2}


def forecast(smoke, checks):
    event = smoke["feature_event"]
    if event["computed"] != 2 or min(event["model_load_seconds"], event["inference_seconds"], event["processed_audio_seconds"]) <= 0:
        raise ValueError("A genuine two-computed-row load/inference smoke is required")
    audio = sum(c["cropped_manifest_audio_seconds"] for c in checks["cohorts"].values())
    rows = sum(c["feature_rows"] for c in checks["cohorts"].values())
    rtf = event["inference_seconds"] / event["processed_audio_seconds"]
    estimate = 2 * (2 * event["model_load_seconds"] + rtf * audio) + .05 * rows + 20
    return {"combined_fine_national_estimated_seconds": estimate, "planning_cap_seconds": 1800,
            "planning_gate_passed": estimate <= 1800, "observed_two_clip_inference_rtf": rtf,
            "assumed_uncached_rows": rows, "cropped_manifest_audio_seconds": audio,
            "formula": "2*(2*load_seconds+RTF*combined_audio_seconds)+0.05*combined_rows+20",
            "uncertainty": "Only two training clips; fixed safety/I-O/head allowances are assumptions, not measured latency"}


def worker(job_path, allocated_cpu, allocation_tag):
    require_allocation(allocated_cpu, allocation_tag)
    job = json.loads(Path(job_path).read_text()); checks = preflight()
    if checks != job["preflight"]: raise ValueError("Preflight changed between parent and worker")
    import numpy as np
    import torch
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    result = {"status": "running", "mode": job["mode"], "allocation_tag": allocation_tag}
    try:
        with pinned_cpu():
            if job["mode"] == "smoke":
                from .feature_dispatch import build_features
                from .runner import inference_records
                chosen = smoke_rows(); cache = Path(job["directory"]) / "features"
                matrix, ids = build_features(inference_records(chosen), "ecapa", cache)
                events = [json.loads(line) for line in (cache / "events.jsonl").read_text().splitlines()]
                if ids != [r["id"] for r in chosen] or matrix.shape != (2, 192) or not np.isfinite(matrix).all():
                    raise ValueError("Genuine smoke feature rows must be finite 2x192 in original order")
                if len(events) != 1 or events[0]["identity"] != checks["feature_identity"]:
                    raise ValueError("Smoke dispatcher identity/events mismatch")
                result.update(status="completed", training_clips=2, training_clip_digest=digest([r["id"] for r in chosen]),
                              feature_shape=list(matrix.shape), features_finite=True, feature_event=events[0],
                              quality="unmeasured: TRAIN resource/shape gate only")
            else:
                from .runner import experiment
                manifest, _, _, _, _ = cohort_rows(job["mode"])
                measured, path = experiment(manifest, "D31", seed=42, train_limit=150, eval_limit=50, split="dev",
                                            allow_exploratory=job["mode"] == "fine", fit_seconds=300, bootstrap=0,
                                            duration=10, labeled_fraction=.8)
                result.update(status=measured["status"], runner_result=str(path), run_id=measured["run_id"],
                              error=measured.get("error"))
                if measured["status"] == "completed" and measured["feature_identities"] != [checks["feature_identity"]]:
                    raise ValueError("Full D31 identity differs from the gated dispatcher identity")
    except Exception as exc:
        result.update(status="failed", error_type=type(exc).__name__, error=str(exc))
    result["native_peak_rss_bytes"] = native_peak()
    if result["native_peak_rss_bytes"] >= MEMORY_LIMIT:
        result.update(status="failed_memory_guard", error="Worker native peak reached 10GiB")
    write_json(job["worker_result"], result)
    return result


def run(mode, allocated_cpu=False, allocation_tag="", smoke_evidence=None):
    if mode not in {"preflight", "smoke", "fine", "national"}: raise ValueError("Unknown D31 operation")
    if mode != "preflight": require_allocation(allocated_cpu, allocation_tag)
    started = time.monotonic(); checks = preflight()
    if mode == "preflight": return {"status": "preflight_only", **checks}
    stamp = utcnow().replace(":", "").replace("-", "").replace(".", "")
    run_id = f"ecapa-{mode}-{stamp}"; directory = Path(".artifacts/ecapa-studies") / run_id; directory.mkdir(parents=True)
    public = Path("results/infrastructure") / f"{run_id}.json"
    result = {"schema": "ecapa-allocated-study-v1", "run_id": run_id, "mode": mode, "status": "running",
              "code_commit": revision(), "source_sha256": sha(__file__), "protocol_sha256": sha("docs/methods/ecapa-run-protocol.md"),
              "allocation_tag": allocation_tag, "started_at": utcnow(), "preflight": checks, "test_audio_accessed": False}
    write_json(public, result)
    try:
        if mode != "smoke":
            if not smoke_evidence: raise ValueError("Passed genuine smoke evidence required before full D31")
            smoke = json.loads(Path(smoke_evidence).read_text())
            if smoke.get("status") != "smoke_passed" or smoke["preflight"] != checks or not smoke["forecast"]["planning_gate_passed"]:
                raise ValueError("Smoke resource/model/cohort/forecast identity differs or did not pass")
            result["smoke_evidence_sha256"] = sha(smoke_evidence)
        worker_result = directory / "worker.json"
        job = {"mode": mode, "preflight": checks, "directory": str(directory), "worker_result": str(worker_result)}
        job_path = directory / "job.json"; write_json(job_path, job)
        deadline = 300 if mode == "smoke" else 1800
        guard = supervise([sys.executable, "-m", "ptdialect.ecapa_study", "_worker", "--job", str(job_path),
                           "--allocated-cpu", "--allocation-tag", allocation_tag], directory / "worker.log",
                          max(.01, deadline - (time.monotonic() - started)))
        result["watchdog"] = guard
        child = json.loads(worker_result.read_text()) if worker_result.exists() else {}
        result["worker"] = child; elapsed = time.monotonic() - started
        if not child: result["error"] = "Child ended without aggregate output; inspect private worker.log"
        result["status"] = child.get("status", "failed") if guard["guard_status"] in {"completed", "failed"} else guard["guard_status"]
        if elapsed >= deadline: result.update(status="timed_out", error="Whole-operation time gate reached")
        if mode == "smoke" and result["status"] == "completed":
            result["forecast"] = forecast(child, checks)
            result["status"] = "smoke_passed" if result["forecast"]["planning_gate_passed"] else "blocked_resource_forecast"
    except Exception as exc:
        result.update(status="failed", error_type=type(exc).__name__, error=str(exc))
    result.update(finished_at=utcnow(), wall_seconds=time.monotonic() - started, evidence=str(public))
    write_json(public, result); return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "smoke", "fine", "national", "_worker"))
    parser.add_argument("--allocated-cpu", action="store_true"); parser.add_argument("--allocation-tag", default="")
    parser.add_argument("--smoke-evidence"); parser.add_argument("--job")
    args = parser.parse_args()
    if args.mode == "_worker":
        result = worker(args.job, args.allocated_cpu, args.allocation_tag)
    else: result = run(args.mode, args.allocated_cpu, args.allocation_tag, args.smoke_evidence)
    print(json.dumps(result if args.mode == "preflight" else {key: result.get(key) for key in ("status", "run_id", "evidence", "error", "forecast")}, indent=2))
    if result["status"] not in {"completed", "preflight_only", "smoke_passed"}: raise SystemExit(2)


if __name__ == "__main__": main()
