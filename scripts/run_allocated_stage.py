"""Supervise one coordinator-allocated research command; preserve every attempt.

The child owns its scientific report. This wrapper commits only resource/process
metadata, never claims that a successful process establishes scientific quality.
"""
import argparse
from datetime import datetime
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

from ptdialect.campaign import DEADLINE
from ptdialect.io import revision, utcnow, write_json
from ptdialect.native_campaign_watchdog import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--seconds', type=int, default=1800)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,70}', args.name) or not command:
        parser.error('Require a short research name and an explicit command after --')
    if not 1 <= args.seconds <= 3700:
        parser.error('Use a bounded1–3700 second allocation')
    branch = subprocess.check_output(['git', 'branch', '--show-current'], text=True).strip()
    if not branch.startswith('codex/'):
        raise ValueError('Use an isolated codex/ research branch')
    reserve = datetime.fromisoformat(DEADLINE).timestamp() - 90 * 60
    remaining = reserve - time.time()
    if remaining <= 0:
        raise ValueError('Reporting reserve has begun; no new model stage starts')
    attempt = args.name + '-' + uuid.uuid4().hex[:12]
    private = Path('.artifacts/allocated-stages') / attempt
    private.mkdir(parents=True, exist_ok=False)
    write_json(private / 'command.json', command)
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        PTDIALECT_DEVICE='cpu', CUDA_VISIBLE_DEVICES='', PYTHONNOUSERSITE='1',
        OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
        VECLIB_MAXIMUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
    # The installed main venv already supplies its editable project. Passing
    # project search paths into isolated MLX children exposes generated project
    # distribution metadata and changes their otherwise immutable identity.
    for name in ('PYTHONPATH', 'PYTHONHOME'):
        env.pop(name, None)
    with (private / 'stdout.log').open('w') as stdout, (private / 'stderr.log').open('w') as stderr:
        guard = run(command, stdout, stderr, environment=env,
            timeout_seconds=min(args.seconds, remaining), rss_limit_bytes=10 * 1024**3,
            checkpoint=private / 'watchdog.json')
    result = dict(schema='allocated-research-stage-process-v1', name=args.name,
        attempt=attempt, created_at=utcnow(), code_commit=revision(), private_output=str(private),
        command_sha256=hashlib.sha256((private / 'command.json').read_bytes()).hexdigest(),
        guard=guard, scientific_quality='Owned by the separate child report; not inferred by this supervisor')
    output = Path('results/infrastructure/allocated-stages') / (attempt + '.json')
    write_json(output, result)
    subprocess.run(['git', 'add', '--', str(output)], check=True)
    subprocess.run(['git', 'commit', '--only', '-m',
        f'Record allocated {args.name} process attempt {guard["status"]}', '--', str(output)], check=True)
    print(output, guard['status'], flush=True)
    if guard['status'] != 'completed' or guard['process_exit_code'] != 0:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
