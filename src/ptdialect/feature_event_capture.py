"""Own feature-event writes without changing extractors or feature cache identity."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import threading
from unittest.mock import patch
from uuid import uuid4

_scope_lock = threading.Lock()
_active = False


class FeatureEventCapture:
    def __init__(self, cache_dir, owner):
        if not isinstance(owner, str) or not re.fullmatch(r"[A-Za-z0-9_.+-]+", owner):
            raise ValueError("Feature-event owner must be a nonempty safe filename component")
        cache = Path(cache_dir)
        self.global_path = (cache / "events.jsonl").resolve()
        self.path = cache / ".events" / f"{owner}-{uuid4().hex}.jsonl"
        self.owner = owner

    def snapshot(self):
        """Read only this scope's log, including partial progress after failure."""
        payload = self.path.read_bytes()
        events = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]
        return {
            "feature_events": events,
            "feature_event_log": {
                "schema": 1,
                "owner": self.owner,
                "path": str(self.path),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "global_source_path": str(self.global_path),
                "event_count": len(events),
                "capture_implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "policy": "Process-local scoped append redirection; never merged into the global log",
            },
        }


@contextmanager
def capture_feature_events(cache_dir, owner):
    """Redirect exact global-event append opens; preserve every other file open.

    This process-local scope is deliberately non-nestable. Other processes
    continue using their own Path.open; there is no global-log read/merge step.
    Destructive writes to the exact event path fail rather than altering it.
    """
    global _active
    capture = FeatureEventCapture(cache_dir, owner)
    with _scope_lock:
        if _active:
            raise RuntimeError("Nested or concurrent feature-event capture is unsupported")
        _active = True
    try:
        capture.path.parent.mkdir(parents=True, exist_ok=True)
        original_open = Path.open
        with original_open(capture.path, "x", encoding="utf-8"):
            pass

        def owned_open(path, mode="r", *args, **kwargs):
            if Path(path).resolve() == capture.global_path:
                if "a" in mode:
                    return original_open(capture.path, mode, *args, **kwargs)
                if any(flag in mode for flag in ("w", "x", "+")):
                    raise ValueError("Only append writes are supported for captured feature events")
            return original_open(path, mode, *args, **kwargs)

        with patch.object(Path, "open", new=owned_open):
            yield capture
    finally:
        with _scope_lock:
            _active = False
