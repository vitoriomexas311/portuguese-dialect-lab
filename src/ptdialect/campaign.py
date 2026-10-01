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
import subprocess
import sys
import time

from .io import utcnow, write_json

DEADLINE = "2026-12-02T05:01:18+00:00"


def run_queue(manifest, method_ids, *, train_limit=150, eval_limit=50, seed=42,
              allow_exploratory=False, commit=True, job_seconds=1200):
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
        command = [sys.executable, "-m", "ptdialect.cli", "experiment", str(manifest), mid,
                   "--seed", str(seed), "--train-limit", str(train_limit), "--eval-limit", str(eval_limit)]
        if allow_exploratory:
            command.append("--allow-exploratory")
        log = logs / f"{mid}-s{seed}-{time.time_ns()}.log"
        started = time.monotonic()
        with log.open("w") as stream:
            try:
                done = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env,
                                      timeout=min(job_seconds, max(1, stop_at-time.time())))
                code = done.returncode
                status = "finished" if code == 0 else "nonzero_exit"
            except subprocess.TimeoutExpired:
                code, status = None, "watchdog_timeout"
        state["jobs"].append({"method_id": mid, "status": status, "exit_code": code,
                              "wall_seconds": time.monotonic()-started, "log": str(log)})
        # A killed child may leave a running record: identify and mark only this job's artifact.
        if status == "watchdog_timeout":
            candidates = sorted((Path("results/experiments") / mid).glob("*.json"), key=lambda p: p.stat().st_mtime)
            if candidates:
                p = candidates[-1]; result = json.loads(p.read_text())
                if result["status"] == "running":
                    result.update(status="timed_out", error="Parent process watchdog terminated child", finished_at=utcnow())
                    write_json(p, result)
        write_json("results/checkpoints/queue.json", state)
        print(f"{mid}: {status}; {state['jobs'][-1]['wall_seconds']:.1f}s", flush=True)
        if commit:
            subprocess.run(["git", "add", "results/experiments", "results/checkpoints/queue.json"], check=True)
            subprocess.run(["git", "commit", "-m", f"research({mid}): record {status} screening evidence"], check=True)
    state["finished_at"] = utcnow()
    write_json("results/checkpoints/queue.json", state)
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
    args = vars(parser.parse_args())
    args["method_ids"] = args.pop("methods")
    args["commit"] = not args.pop("no_commit")
    run_queue(**args)


if __name__ == "__main__":
    main()
