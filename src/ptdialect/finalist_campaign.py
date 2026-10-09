"""Execute only committed frozen finalist recipes; no test-based reselection."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .benchmark import benchmark_identity
from .campaign import DEADLINE, finish_interrupted
from .io import read_committed_json, read_jsonl, utcnow, write_json


def committed_selection(path):
    path = Path(path)
    selection = read_committed_json(path)
    current = path.read_bytes()
    if not selection.get("finalists") or not selection.get("test_recipe"):
        raise ValueError("Missing frozen finalists or recipe")
    return selection, hashlib.sha256(current).hexdigest()


def completed_match(selection, method, seed, duration):
    for path in sorted((Path("results/experiments") / method).glob("*.json"), reverse=True):
        row = json.loads(path.read_text())
        if (row.get("status") == "completed" and row.get("evaluation_split") == "test"
                and row.get("seed") == seed and row.get("condition_seconds") == duration
                and row.get("selection_freeze") == selection):
            return str(path)
    return None


def run(manifest, selection_file, *, durations=(3, 10, 30), job_seconds=1800, commit=True):
    selection, freeze_sha = committed_selection(selection_file)
    records = read_jsonl(manifest)
    if selection["benchmark_identity"] != benchmark_identity(records):
        raise ValueError("Manifest differs from committed finalist selection")
    recipe = selection["test_recipe"]
    if any(d not in recipe["duration_seconds"] for d in durations):
        raise ValueError("Duration is outside frozen recipe")
    stop_at = datetime.fromisoformat(DEADLINE).timestamp() - 90*60
    checkpoint = Path("results/checkpoints") / f"finalists-{Path(selection_file).stem}-{freeze_sha[:12]}.json"
    state = json.loads(checkpoint.read_text()) if checkpoint.exists() else {
        "started_at": utcnow(), "selection_file": str(selection_file),
        "selection_sha256": freeze_sha, "jobs": [], "unavailable_conditions": []}
    if state['selection_sha256']!=freeze_sha or Path(state['selection_file']).resolve()!=Path(selection_file).resolve():
        raise ValueError('Existing finalist checkpoint belongs to another exact freeze')
    state.pop('finished_at',None);state.pop('stopped_reason',None)
    test_durations = [float(r["duration"]) for r in records if r["split"] == "test"]
    # Short clips are valid for the prespecified up-to3/up-to10 cap. Historical
    # exact-length skips are retained as superseded metadata, never test scores.
    mistaken=[u for u in state['unavailable_conditions'] if u['requested_seconds']<=10 and test_durations]
    if mistaken:
        state.setdefault('superseded_unavailable_conditions',[]).extend(mistaken)
        state['unavailable_conditions']=[u for u in state['unavailable_conditions'] if u not in mistaken]
    env = dict(os.environ, PTDIALECT_DEVICE="cpu", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
               TOKENIZERS_PARALLELISM="false")
    logs = Path(".artifacts/logs"); logs.mkdir(parents=True, exist_ok=True)
    for duration in durations:
        if not test_durations or (duration>10 and max(test_durations) < duration):
            unavailable={"requested_seconds": duration,
                "maximum_test_clip_seconds": max(test_durations, default=0),
                "reason": "No natural test clip reaches this duration; do not pad or concatenate to invent evidence"}
            if unavailable not in state['unavailable_conditions']:state['unavailable_conditions'].append(unavailable)
            write_json(checkpoint, state)
            continue
        for method in selection["finalists"]:
            if method == "D35":
                raise ValueError("D35 finalist needs its explicit allocated adapter-refit protocol; no cached-head substitution")
            for seed in recipe["seeds"]:
                if time.time() >= stop_at:
                    state.update(stopped_reason="reporting_reserve", finished_at=utcnow())
                    write_json(checkpoint, state)
                    if commit:
                        subprocess.run(["git", "add", str(checkpoint)], check=True)
                        subprocess.run(["git", "commit", "-m", "research(finalists): checkpoint reporting reserve stop"], check=True)
                    return state
                prior = completed_match(selection, method, seed, duration)
                if prior:
                    if not any(j['method_id']==method and j['seed']==seed and j['duration']==duration
                               and j['status'] in {'finished','reused_completed'} for j in state['jobs']):
                        state["jobs"].append({"method_id": method, "seed": seed, "duration": duration,
                                              "status": "reused_completed", "evidence": prior})
                    write_json(checkpoint, state)
                    continue
                command = [sys.executable, "-m", "ptdialect.cli", "experiment", str(manifest), method,
                    "--split", "test", "--selection-file", str(selection_file), "--seed", str(seed),
                    "--duration", str(duration), "--train-limit", str(recipe["maximum_per_label_train"]),
                    "--eval-limit", str(recipe["maximum_per_label_test"]),
                    "--labeled-fraction", str(recipe["labeled_fraction"]),
                    "--bootstrap", str(recipe["bootstrap_speaker_resamples"])]
                if selection.get("benchmark_track") == "exploratory":
                    command.append("--allow-exploratory")
                for parameter, value in selection.get("selected_estimator_parameters", {}).get(method, {}).items():
                    if parameter != "C":
                        raise ValueError(f"Unsupported frozen estimator parameter {parameter}")
                    command += ["--regularization", str(value)]
                override = selection.get("selected_feature_model_overrides", {}).get(method, {})
                if override:
                    if set(override) != {"whisper"}:
                        raise ValueError("Unsupported frozen feature model override")
                    command += ["--whisper-model", override["whisper"]]
                folder = Path("results/experiments") / method
                before = set(folder.glob("*.json"))
                started = time.monotonic()
                log = logs / f"final-{method}-{duration}s-s{seed}-{time.time_ns()}.log"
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
                owned = sorted(set(folder.glob("*.json")) - before)
                if status != "finished":
                    finish_interrupted(owned, "timed_out" if status == "watchdog_timeout" else "failed",
                                       f"Finalist parent observed {status}, exit {code}")
                state["jobs"].append({"method_id": method, "seed": seed, "duration": duration,
                    "status": status, "exit_code": code, "wall_seconds": time.monotonic()-started,
                    "evidence": [str(p) for p in owned], "log": str(log)})
                write_json(checkpoint, state)
                print(json.dumps(state["jobs"][-1]), flush=True)
                if commit:
                    subprocess.run(["git", "add", *[str(p) for p in owned], str(checkpoint)], check=True)
                    subprocess.run(["git", "commit", "-m", f"research({method}): frozen {duration}s test seed {seed} {status}"], check=True)
    state["finished_at"] = utcnow()
    write_json(checkpoint, state)
    if commit:
        subprocess.run(["git", "add", str(checkpoint)], check=True)
        subprocess.run(["git", "commit", "-m", "research(finalists): finalize frozen evaluation checkpoint"], check=True)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("selection_file")
    parser.add_argument("--durations", type=int, nargs="+", default=[3, 10, 30])
    parser.add_argument("--job-seconds", type=int, default=1800)
    parser.add_argument("--no-commit", action="store_true")
    args = vars(parser.parse_args()); args["commit"] = not args.pop("no_commit")
    run(**args)


if __name__ == "__main__":
    main()
