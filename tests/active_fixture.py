"""Synthetic AL contract fixture; no real audio or corpus score."""
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np


def fixture(width=8):
    rows=[]
    for split,groups in (('train',20),('dev',4),('test',2)):
        for label in ('A','B'):
            for group in range(groups):
                for clip in range(2):
                    key=f'{split}-{label}-{group}-{clip}'
                    rows.append(dict(id=key,path=f'unopened/{key}.wav',speaker_id=f'{split}-{label}-{group}',
                        recording_id=key,label=label,duration=1.,split=split,dataset='synthetic-control',
                        label_level='synthetic',text='reference must not reach features'))
    rng=np.random.default_rng(91)
    mapping={}
    for row in rows:
        vector=rng.normal(size=width)
        vector[:min(width,8)]+=.45 if row['label']=='B' else -.45
        mapping[row['id']]=vector.astype(np.float32)
    return rows,mapping


def run_fixture(module,width=8,detector_method=None):
    import os
    rows,mapping=fixture(width)
    def build(records,name,cache):
        assert all(set(r)<={'id','path','duration','start','end','asr_text','phones'} for r in records)
        assert all(not r['id'].startswith('test-') for r in records)
        if detector_method is not None:
            from ptdialect import features
            cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
            for component in ('xlsr','wavlm','whisper'):
                with features._model_lock(cache):pass
                with (cache/'events.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(synthetic=True,rows=len(records),computed=0,cache_hits=len(records),
                        identity=dict(feature=component,model_id=features.MODELS[component],revision='a'*40,
                                      implementation_sha256='b'*64,versions={'synthetic':'fixture'},max_seconds=10,sample_rate=16000)))+'\n')
        return np.stack([mapping[r['id']] for r in records]),[r['id'] for r in records]
    original=Path.cwd()
    with tempfile.TemporaryDirectory() as temporary:
        try:
            os.chdir(temporary)
            with patch.object(module,'read_jsonl',return_value=rows), \
                 patch.object(module,'summary',return_value={label:{'primary_eligible':True} for label in ('A','B')}), \
                 patch.object(module,'build_features',side_effect=build),patch.object(module,'revision',return_value='synthetic-source'):
                args=dict(feature='fixture',seeds=(17,))
                if detector_method is not None:args.update(feature='multi_encoder',detector_method=detector_method)
                module.simulate('not-opened-manifest',**args)
            outputs=[]
            for path in sorted(Path('results/active').glob('*/*.json')):
                result=json.loads(path.read_text())
                if 'strategy' not in result:continue
                outputs.append({key:result[key] for key in ('strategy','seed','status','feature','labels','initial_seed_digest',
                    'evaluation_digest','pool_seconds','notes','area_under_learning_curve')})
                outputs[-1]['rounds']=[{key:row[key] for key in ('round','labeled_seconds','labeled_clips','labeled_speakers','metrics')} for row in result['rounds']]
                if detector_method is not None:
                    outputs[-1].update(detector_method=result['detector_method'],feature_audit=result['feature_audit'],output_namespace=path.parent.name)
            return outputs
        finally:os.chdir(original)
