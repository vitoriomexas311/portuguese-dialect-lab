"""Scoped D11 checkpoint variants; no extractor file edits or cache flushing."""
from __future__ import annotations
from contextlib import contextmanager
import hashlib
from pathlib import Path

WHISPER_MODELS = {"openai/whisper-small": 768, "openai/whisper-medium": 1024, "openai/whisper-large-v3": 1280}


def helper_sha256():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def normalize_overrides(overrides=None):
    overrides = {} if overrides is None else dict(overrides)
    if set(overrides) - {"whisper"} or any(value not in WHISPER_MODELS for value in overrides.values()):
        raise ValueError("Only full openai/whisper-small, openai/whisper-medium or openai/whisper-large-v3 IDs are supported")
    return overrides


@contextmanager
def scoped_feature_models(overrides=None, duration=None):
    """Serialize use within a process; restore dictionaries/pins even on failure."""
    from . import features
    overrides = normalize_overrides(overrides)
    models, widths, pins = features.MODELS, features.FEATURE_BLOCKS, features.MODEL_REVISIONS
    old_models, old_widths, old_pins = dict(models), dict(widths), dict(pins)
    old_duration = features.MAX_SECONDS
    try:
        if "whisper" in overrides:
            features.MODELS["whisper"] = overrides["whisper"]
            features.FEATURE_BLOCKS["whisper"] = (2 * WHISPER_MODELS[overrides["whisper"]],)
        if duration is not None:
            features.MAX_SECONDS = int(duration)
        yield {"feature_model_overrides": overrides, "helper_sha256": helper_sha256(),
               "whisper_feature_width": sum(features.FEATURE_BLOCKS["whisper"])}
    finally:
        features.MODELS = models; models.clear(); models.update(old_models)
        features.FEATURE_BLOCKS = widths; widths.clear(); widths.update(old_widths)
        features.MODEL_REVISIONS = pins; pins.clear(); pins.update(old_pins)
        features.MAX_SECONDS = old_duration
