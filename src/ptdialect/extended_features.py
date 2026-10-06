"""New outer feature routes; frozen dispatcher and all existing cache keys stay intact."""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
from .benchmark import DataError
WIDTHS=(2048,1536,1536,2048)

NAME='multi_encoder_qwen'
COMPONENTS=('xlsr','wavlm','whisper','qwen_encoder')
MODEL_IDS={'xlsr':'facebook/wav2vec2-xls-r-300m','wavlm':'microsoft/wavlm-base-plus',
           'whisper':'openai/whisper-small','qwen_encoder':'Qwen/Qwen3-ASR-0.6B'}


def routing_provenance(name):
    if name!=NAME:return {}
    return dict(feature=NAME,components=list(COMPONENTS),widths=list(WIDTHS),model_ids=dict(MODEL_IDS),
        outer_router_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        estimator_source_sha256=hashlib.sha256(Path(__file__).with_name('four_encoder.py').read_bytes()).hexdigest(),
        supported_whole_duration_seconds=list(range(1,11)))


def validate_components(identities):
    from .mlx_features import MODEL_ID,validate_pin
    indexed={}
    for identity in identities:
        name=identity.get('feature')
        if name not in COMPONENTS:raise DataError('D38 component identity contains an unsupported feature')
        if name in indexed and indexed[name]!=identity:raise DataError('Ambiguous D38 component provenance')
        indexed[name]=identity
    if set(indexed)!=set(COMPONENTS):raise DataError('D38 requires explicit provenance for all four components')
    for name,identity in indexed.items():
        pin=identity.get('revision')
        if identity.get('model_id')!=MODEL_IDS[name] or not isinstance(pin,str) or len(pin)!=40 or any(c not in '0123456789abcdef' for c in pin):
            raise DataError('D38 component model identity/pin differs from the declared backbone')
    validate_pin({MODEL_ID:indexed['qwen_encoder']['revision']})
    return indexed


def build_features(records,name,cache_dir,*,duration=None,revisions=None):
    from . import features,feature_dispatch
    if name!=NAME:
        return feature_dispatch.build_features(records,name,cache_dir,duration=duration,revisions=revisions)
    from .mlx_features import ALLOWED_RECORD_KEYS
    from .model_variants import scoped_feature_models
    duration=features.MAX_SECONDS if duration is None else duration
    if not np.isfinite(duration) or not float(duration).is_integer() or not 1<=duration<=10:
        raise DataError('D38 supports whole1–10s clips; a30s condition is unavailable, never silently recapped')
    if any(set(record)-ALLOWED_RECORD_KEYS for record in records):raise DataError('D38 feature inputs must exclude labels/references/descriptive fields')
    if any(features.MODELS[key]!=MODEL_IDS[key] for key in COMPONENTS[:3]):raise DataError('D38 fixes the original three encoder checkpoints; no scoped backbone substitution')
    with scoped_feature_models({},duration):
        if revisions is not None:
            supplied=dict(revisions);features.MODEL_REVISIONS.clear();features.MODEL_REVISIONS.update(supplied)
        triple,ids=feature_dispatch.build_features(records,'multi_encoder',cache_dir)
        qwen,qids=feature_dispatch.build_features(records,'qwen_encoder',cache_dir)
    expected=[r['id'] for r in records]
    if ids!=expected or qids!=expected:raise DataError('D38 component feature IDs/order differ')
    if np.shape(triple)!=(len(records),5120) or np.shape(qwen)!=(len(records),2048):raise DataError('D38 component feature width/row count differs')
    result=np.concatenate([triple,qwen],axis=1).astype(np.float32,copy=False)
    if not np.isfinite(result).all():raise DataError('Nonfinite D38 features')
    return result,expected


def runtime_provenance(duration,pins):
    """Describe all four exact pinned runtimes without loading a speech model."""
    from . import features
    from .mlx_features import identity as qwen_identity
    from .model_variants import scoped_feature_models
    supplied=dict(pins)
    if any(model not in supplied for model in MODEL_IDS.values()):
        raise DataError('D38 runtime metadata requires all four explicit model pins')
    if any(features.MODELS[key]!=MODEL_IDS[key] for key in COMPONENTS[:3]):
        raise DataError('D38 runtime fixes the original encoder model IDs')
    with scoped_feature_models({},duration):
        features.MODEL_REVISIONS.clear();features.MODEL_REVISIONS.update(supplied)
        components=[features._identity(name) for name in COMPONENTS[:3]]
        components.append(qwen_identity(duration,supplied))
    validate_components(components)
    return components
