"""Route supplemental features without changing established extractor/cache source."""
from __future__ import annotations
import hashlib
import importlib.metadata
from pathlib import Path


def build_features(records,name,cache_dir,*,duration=None,revisions=None):
    from . import features
    if name=='qwen_encoder':
        from .mlx_features import build_qwen_features
        return build_qwen_features(records,cache_dir,
            duration=features.MAX_SECONDS if duration is None else duration,
            revisions=features.MODEL_REVISIONS if revisions is None else revisions)
    if name=='ecapa':
        original=features._identity
        def ecapa_identity(requested):
            result=original(requested)
            if requested=='ecapa':
                versions={}
                for package in ('speechbrain','torchaudio'):
                    try: versions[package]=importlib.metadata.version(package)
                    except importlib.metadata.PackageNotFoundError: versions[package]='missing'
                result.update(optional_versions=versions,
                    feature_dispatch_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
            return result
        try:
            features._identity=ecapa_identity
            return features.build_features(records,name,cache_dir)
        finally:
            features._identity=original
    return features.build_features(records,name,cache_dir)
