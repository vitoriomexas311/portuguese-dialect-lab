"""Small commands with explicit manifests and experiment evidence."""
from __future__ import annotations

import argparse
import json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("manifest")
    prepare.add_argument("--output", default=".artifacts/data/benchmark.jsonl")
    prepare.add_argument("--labels", nargs="+")
    prepare.add_argument("--per-speaker", type=int, default=20)
    prepare.add_argument("--max-per-label", type=int, default=600)
    prepare.add_argument("--evidence", default="results/data/benchmark.json")
    validate = sub.add_parser("validate")
    validate.add_argument("manifest")
    run = sub.add_parser("experiment")
    run.add_argument("manifest")
    run.add_argument("method_id")
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--train-limit", type=int, default=150)
    run.add_argument("--eval-limit", type=int, default=50)
    run.add_argument("--split", choices=["dev", "test"], default="dev")
    run.add_argument("--allow-exploratory", action="store_true")
    run.add_argument("--fit-seconds", type=int, default=300)
    run.add_argument("--bootstrap", type=int, default=0)
    run.add_argument("--duration", type=int, default=10)
    run.add_argument("--labeled-fraction", type=float, default=.8)
    run.add_argument("--selection-file", default="results/selection.json")
    run.add_argument("--regularization", type=float, help="Recorded C override for compatible classifiers; tuning is not a new method")
    run.add_argument("--whisper-model", choices=("openai/whisper-small", "openai/whisper-medium", "openai/whisper-large-v3"), help="D11 checkpoint variant; same method ID")
    sub.add_parser("report")
    active = sub.add_parser("active")
    active.add_argument("manifest")
    active.add_argument("--feature", default="xlsr_mean")
    active.add_argument("--train-limit", type=int, default=150)
    active.add_argument("--eval-limit", type=int, default=50)
    active.add_argument("--allow-exploratory", action="store_true")
    active.add_argument("--detector-method", choices=("D27",), help="Actual three-head AL detector; requires --feature multi_encoder and existing caches")
    freeze = sub.add_parser("freeze")
    freeze.add_argument("manifest")
    freeze.add_argument("--selection-file", default="results/selection.json")
    freeze.add_argument("--allow-exploratory", action="store_true")
    args = vars(p.parse_args())
    command = args.pop("command")
    if command == "prepare":
        from .benchmark import prepare_manifest
        print(json.dumps(prepare_manifest(args.pop("manifest"), **args), indent=2))
    elif command == "validate":
        from .benchmark import summary, validate_isolation
        from .io import read_jsonl
        rows = read_jsonl(args["manifest"])
        validate_isolation(rows)
        print(json.dumps(summary(rows), indent=2))
    elif command == "experiment":
        from .runner import experiment
        result, _ = experiment(**args)
        if result["status"] != "completed":
            raise SystemExit(2)
    elif command == "report":
        from .reporting import report
        report()
    elif command == "active":
        from .active import simulate
        simulate(**args)
    elif command == "freeze":
        from .runner import freeze_selection
        print(json.dumps(freeze_selection(**args), indent=2))


if __name__ == "__main__":
    main()
