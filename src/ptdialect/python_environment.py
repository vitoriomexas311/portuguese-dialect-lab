"""Launcher isolation from inherited Python path/home; no package/source edits."""
from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
import os
import threading

KEYS=('PYTHONPATH','PYTHONHOME')
_LOCK=threading.RLock()


def child_environment(base=None):
    """Copy an environment for an installed interpreter without path injection."""
    env=dict(os.environ if base is None else base)
    for name in KEYS:env.pop(name,None)
    return env


@contextmanager
def clean_python_environment():
    """Temporarily isolate child-interpreter discovery and restore caller state.

    This serializes our nested launcher scopes. It is not an OS sandbox or a
    promise about unrelated threads that directly mutate global os.environ.
    """
    with _LOCK:
        previous={name:os.environ.get(name) for name in KEYS}
        try:
            for name in KEYS:os.environ.pop(name,None)
            yield
        finally:
            for name,value in previous.items():
                if value is None:os.environ.pop(name,None)
                else:os.environ[name]=value


def isolated_python_environment(function):
    @wraps(function)
    def wrapped(*args,**kwargs):
        with clean_python_environment():return function(*args,**kwargs)
    return wrapped
