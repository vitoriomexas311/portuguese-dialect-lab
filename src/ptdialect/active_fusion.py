"""Optional genuine D27 AL support; cached features and revealed training labels only."""
from __future__ import annotations
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from unittest.mock import patch
import numpy as np
from sklearn.preprocessing import StandardScaler
from . import features
from .io import digest


class ActiveCacheUnavailable(features.FeatureUnavailable):
    def __init__(self,message,audit):
        super().__init__(message);self.audit=audit


def cached_multi_features(records,cache_dir,build):
    """No-op shared model lock only while every extraction endpoint is denied."""
    from . import mlx_features
    audit=dict(strict_cache_only=True,forbidden_calls={},read_only_lock_bypasses=0)
    if features.MAX_SECONDS!=10:
        raise ActiveCacheUnavailable('D27 AL protocol requires the existing10s feature condition',audit)
    if any(set(record)-{'id','path','duration','start','end','asr_text','phones'} for record in records):
        raise ActiveCacheUnavailable('D27 AL feature records must exclude labels/references/descriptive metadata',audit)
    event_path=Path(cache_dir)/'events.jsonl'
    offset=event_path.stat().st_size if event_path.exists() else 0
    def blocked(name):
        def fail(*args,**kwargs):
            audit['forbidden_calls'][name]=audit['forbidden_calls'].get(name,0)+1
            raise features.FeatureUnavailable('D27 active cache-only guard forbids '+name)
        return fail
    def cached_read(*args,**kwargs):
        audit['read_only_lock_bypasses']+=1
        return nullcontext()
    try:
        with patch.object(features,'_FrozenEncoder',side_effect=blocked('_FrozenEncoder')), \
             patch.object(features,'_audio',side_effect=blocked('_audio')), \
             patch.object(mlx_features,'_execute',side_effect=blocked('mlx_execute')), \
             patch.object(features,'_model_lock',side_effect=cached_read):
            matrix,ids=build(records,'multi_encoder',cache_dir)
        if np.shape(matrix)!=(len(records),5120) or not np.isfinite(matrix).all():
            raise ValueError('D27 AL requires finite5120-wide frozen encoder features')
        events=[]
        if event_path.exists():
            with event_path.open() as stream:
                stream.seek(offset)
                for line in stream:
                    if not line.strip():continue
                    event=json.loads(line);identity=event.get('identity',{});name=identity.get('feature')
                    if name in ('xlsr','wavlm','whisper') and identity.get('model_id')==features.MODELS[name] and event.get('rows')==len(records):
                        events.append(event)
        by_name={event['identity']['feature']:event for event in events}
        if set(by_name)!= {'xlsr','wavlm','whisper'} or any(event.get('computed')!=0 or event.get('cache_hits')!=len(records) for event in by_name.values()):
            raise ValueError('D27 AL needs complete actual all-hit events for all three frozen encoders')
        for event in by_name.values():
            identity=event['identity'];pin=identity.get('revision');source=identity.get('implementation_sha256')
            if (not isinstance(pin,str) or len(pin)!=40 or not isinstance(source,str) or len(source)!=64
                or any(c not in '0123456789abcdef' for c in pin+source) or not isinstance(identity.get('versions'),dict)
                or identity.get('max_seconds')!=10 or identity.get('sample_rate')!=16000):
                raise ValueError('D27 AL feature events need immutable model pins, source hashes and package versions')
        audit.update(feature_identities=[by_name[name]['identity'] for name in ('xlsr','wavlm','whisper')],
            feature_events=events,feature_events_digest=digest(events),event_stream_start_byte=offset,
            event_stream_end_byte=event_path.stat().st_size,
            model_definition=dict(method_id='D27',factory='ptdialect.methods.make_estimator',heads=3,C=1,max_iter=400,
                class_weight='balanced',fusion='equal_probability_mean',head_scaling='each head fits labeled training block only'),
            geometry='separate StandardScaler fitted only to labeled concatenated features; used for distance/BADGE projection',
            committee='disagreement among the three actual fitted encoder heads; not the legacy C=.1/1/10 committee',
            badge='proxy residual from actual ensemble probability times fixed-projected concatenated geometry; not an exact multi-head loss gradient',
            fitting_versions={name:importlib.metadata.version(name) for name in ('numpy','scipy','scikit-learn')},
            head_thread_environment={name:os.environ.get(name) for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},
            implementation_sources={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in
                                    ('active.py','active_fusion.py','methods.py','estimators.py')})
        return matrix,ids,audit
    except Exception as exc:
        audit['error']=f'{type(exc).__name__}: {exc}'
        raise ActiveCacheUnavailable(str(exc),audit) from exc


def fit_d27(X,y,n_classes,seed):
    from .methods import make_estimator
    # Geometry is distinct from the estimator's independent per-block scalers.
    geometry=StandardScaler().fit(X)
    estimator=make_estimator('D27',n_classes,seed).fit(X,y)
    return geometry,estimator


def component_probabilities(model,X):
    blocks=model._blocks(X)
    probabilities=np.asarray([member.predict_proba(block) for member,block in zip(model.models_,blocks)])
    if probabilities.shape!=(3,len(X),model.n_classes) or not np.allclose(probabilities.mean(axis=0),model.predict_proba(X),atol=1e-6):
        raise ValueError('D27 acquisition committee must be the actual fitted three-head vote')
    return probabilities
