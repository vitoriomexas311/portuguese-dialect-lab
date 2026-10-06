"""Small atomic, inspectable experiment artifacts."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(value, f, indent=2, sort_keys=True, default=str, allow_nan=False)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def read_committed_json(path):
    """Read a scientific selection only when its bytes match repository HEAD."""
    path = Path(path)
    try:
        relative = path.resolve().relative_to(Path.cwd().resolve())
        committed = subprocess.check_output(["git", "show", f"HEAD:{relative.as_posix()}"], stderr=subprocess.DEVNULL)
    except (ValueError, subprocess.CalledProcessError) as exc:
        raise ValueError("Scientific selection must be a committed file inside the current repository") from exc
    if committed != path.read_bytes():
        raise ValueError("Scientific selection differs from its committed HEAD bytes")
    return json.loads(committed)


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(path)
