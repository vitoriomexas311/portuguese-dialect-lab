"""Serial development comparisons on pre-audited genuine source/hierarchy cohorts."""
import json
from pathlib import Path

from ptdialect.campaign import run_queue


def main():
    configuration = json.loads(Path("configs/context-screening.v1.json").read_text())
    for job in configuration["jobs"]:
        run_queue(**job, train_limit=150, eval_limit=50, seed=42, commit=True, job_seconds=1200)


if __name__ == "__main__":
    main()
