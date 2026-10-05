"""Sequential local queue with per-job watchdogs and granular evidence commits.

This runner never provisions paid compute, accesses production services, or
publishes datasets. Stop/restart safely: completed matching runs are skipped.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .io import digest, read_jsonl, utcnow, write_json

DEADLINE = "2026-12-02T05:01:18+00:00"


def matching_completed(manifest, method_id, *, train_limit, eval_limit, seed,
                       allow_exploratory, output_root="results/experiments"):
    """Resume only an identical completed default screening recipe.

    Failed/blocked jobs are retried. Source versions remain in each result;
    --rerun is required when intentionally repeating a changed implementation.
    """
    from .benchmark import balanced_subset, benchmark_identity, summary
    from .runner import labeled_pool_split
    records = read_jsonl(manifest)
    info = summary(records)
    labels = sorted(k for k, v in info.items() if v["primary_eligible"])
    if allow_exploratory:
        labels = sorted(k for k, v in info.items() if v["splits"]["train"]["speakers"] >= 2
                        and v["splits"]["dev"]["speakers"] >= 2)
    train = balanced_subset([r for r in records if r["split"] == "train" and r["label"] in labels], train_limit, seed=42)
    labeled, _ = labeled_pool_split(train, .8, seed)
    evaluation = balanced_subset([r for r in records if r["split"] == "dev" and r["label"] in labels], eval_limit, seed=42)
    expected = {"status": "completed", "method_id": method_id, "seed": seed,
                "evaluation_split": "dev", "condition_seconds": 10, "labeled_fraction": .8,
                "estimator_parameters": {}, "labels": labels,
                "benchmark_track": "exploratory" if allow_exploratory else "primary",
                "manifest_digest": digest(records), "benchmark_identity": benchmark_identity(records),
                "training_digest": digest([r["id"] for r in labeled]),
                "evaluation_digest": digest([r["id"] for r in evaluation])}
    for path in sorted((Path(output_root) / method_id).glob("*.json"), reverse=True):
        row = json.loads(path.read_text())
        if all(row.get(k) == v for k, v in expected.items()):
            return str(path)
    return None


def finish_interrupted(paths, status, message):
    """Finalize only newly created running records owned by this child job."""
    for path in paths:
        result = json.loads(path.read_text())
        if result.get("status") == "running":
            result.update(status=status, error=message, finished_at=utcnow())
            write_json(path, result)


def run_queue(manifest, method_ids, *, train_limit=150, eval_limit=50, seed=42,
              allow_exploratory=False, commit=True, job_seconds=1200, rerun=False):
    logs = Path(".artifacts/logs")
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PTDIALECT_DEVICE="cpu", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")
    # Preserve the final 90-minute reporting reserve.
    stop_at = datetime.fromisoformat(DEADLINE).timestamp() - 90 * 60
    state = {"started_at": utcnow(), "manifest": str(manifest), "methods": method_ids, "jobs": []}
    for mid in method_ids:
        if time.time() >= stop_at:
            state["stopped_reason"] = "reporting_reserve"
            break
        prior = None if rerun else matching_completed(manifest, mid, train_limit=train_limit,
                    eval_limit=eval_limit, seed=seed, allow_exploratory=allow_exploratory)
        if prior:
            state["jobs"].append({"method_id": mid, "status": "reused_completed", "evidence": prior})
            write_json("results/checkpoints/queue.json", state)
            print(f"{mid}: reused completed evidence {prior}", flush=True)
            continue
        command = [sys.executable, "-m", "ptdialect.cli", "experiment", str(manifest), mid,
                   "--seed", str(seed), "--train-limit", str(train_limit), "--eval-limit", str(eval_limit)]
        if allow_exploratory:
            command.append("--allow-exploratory")
        log = logs / f"{mid}-s{seed}-{time.time_ns()}.log"
        started = time.monotonic()
        folder = Path("results/experiments") / mid
        before = set(folder.glob("*.json"))
        with log.open("w") as stream:
            child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                     env=env, start_new_session=True)
            try:
                code = child.wait(timeout=min(job_seconds, max(1, stop_at-time.time())))
                status = "finished" if code == 0 else "nonzero_exit"
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()
                code, status = None, "watchdog_timeout"
        state["jobs"].append({"method_id": mid, "status": status, "exit_code": code,
                              "wall_seconds": time.monotonic()-started, "log": str(log)})
        if status != "finished":
            finish_interrupted(set(folder.glob("*.json")) - before,
                               "timed_out" if status == "watchdog_timeout" else "failed",
                               f"Parent observed {status}; child exit code {code}")
        write_json("results/checkpoints/queue.json", state)
        print(f"{mid}: {status}; {state['jobs'][-1]['wall_seconds']:.1f}s", flush=True)
        if commit:
            owned = sorted(str(p) for p in set(folder.glob("*.json")) - before)
            subprocess.run(["git", "add", *owned, "results/checkpoints/queue.json"], check=True)
            subprocess.run(["git", "commit", "-m", f"research({mid}): record {status} screening evidence"], check=True)
    state["finished_at"] = utcnow()
    write_json("results/checkpoints/queue.json", state)
    if commit:
        subprocess.run(["git", "add", "results/checkpoints/queue.json"], check=True)
        subprocess.run(["git", "commit", "-m", "research(queue): finalize sequential screening checkpoint"], check=True)
    return state


def main():
    from .methods import PRIMARY_METHOD_IDS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--methods", nargs="+", default=list(PRIMARY_METHOD_IDS))
    parser.add_argument("--train-limit", type=int, default=150)
    parser.add_argument("--eval-limit", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-exploratory", action="store_true")
    parser.add_argument("--job-seconds", type=int, default=1200)
    parser.add_argument("--no-commit", action="store_true")
    parser.add_argument("--rerun", action="store_true", help="Repeat completed recipes, e.g. after intentional implementation changes")
    args = vars(parser.parse_args())
    args["method_ids"] = args.pop("methods")
    args["commit"] = not args.pop("no_commit")
    run_queue(**args)


if __name__ == "__main__":
    main()
