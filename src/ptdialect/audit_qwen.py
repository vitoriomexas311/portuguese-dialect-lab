"""Audit isolated community runtime and stage pinned official Qwen assets; never load models."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import time
from urllib.request import Request, urlopen
import zipfile
from huggingface_hub import HfApi, hf_hub_download
from .io import digest, revision, utcnow, write_json
from .stage_medium import sha256

MODEL_ID = 'Qwen/Qwen3-ASR-0.6B'
PIN = '5eb144179a02acc5e5ba31e748d22b0cf3e303b0'
PACKAGE_VERSION = '0.4.4'


def request(url):
    with urlopen(Request(url, headers={'User-Agent': 'ptdialect-research'}), timeout=60) as response:
        return response.read()


def audit(venv, model_dir, output, lock):
    started = time.monotonic()
    # importlib.metadata inspects files without importing mlx_qwen3_asr or mlx.
    inspection = r'''
import hashlib,json,platform,sys
from importlib.metadata import distribution,distributions
from pathlib import Path
p=distribution('mlx-qwen3-asr')
files=[]
for entry in sorted(p.files,key=str):
 name=str(entry)
 if name.startswith('mlx_qwen3_asr/') and '__pycache__' not in name or 'licenses/LICENSE' in name:
  path=Path(p.locate_file(entry))
  files.append(dict(path=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size))
print(json.dumps(dict(version=p.version,site_packages=str(p.locate_file('')),license=p.metadata.get('License-Expression'),
 requires_dist=p.metadata.get_all('Requires-Dist'),files=files,python=sys.version,platform=platform.platform(),
 distributions=sorted([dict(name=d.metadata['Name'],version=d.version) for d in distributions()],key=lambda d:d['name'].lower()))))
'''
    installed = json.loads(subprocess.check_output([str(Path(venv)/'bin/python'), '-c', inspection], text=True))
    if installed['version'] != PACKAGE_VERSION:
        raise ValueError('Installed runtime differs from audit target0.4.4')
    pypi_url = f'https://pypi.org/pypi/mlx-qwen3-asr/{PACKAGE_VERSION}/json'
    release = json.loads(request(pypi_url))
    wheel = next(item for item in release['urls'] if item['filename'].endswith('.whl'))
    wheel_bytes = request(wheel['url'])
    wheel_sha = hashlib.sha256(wheel_bytes).hexdigest()
    if wheel_sha != wheel['digests']['sha256']:
        raise ValueError('Released wheel SHA mismatch')
    with zipfile.ZipFile(io.BytesIO(wheel_bytes)) as archive:
        for item in installed['files']:
            if hashlib.sha256(archive.read(item['path'])).hexdigest() != item['sha256']:
                raise ValueError('Installed source differs from released wheel: '+item['path'])
    lock_path = Path(lock); lock_path.parent.mkdir(parents=True,exist_ok=True)
    lock_path.write_text('# Isolated MLX ASR environment snapshot; not core requirements. No package extras assumed.\n'+
                         '\n'.join(f"{d['name']}=={d['version']}" for d in installed['distributions'])+'\n')
    report = dict(status='staging', started_at=utcnow(), code_commit=revision(), implementation_sha256=sha256(__file__),
        scope='Metadata/file download and hashing only; no runtime/model import, load, audio read or speech inference',
        package=dict(name='mlx-qwen3-asr',**installed,source_tree_sha256=digest(installed['files']),
            released_wheel=dict(filename=wheel['filename'],url=wheel['url'],sha256=wheel_sha,
                expected_sha256=wheel['digests']['sha256'],bytes=len(wheel_bytes),all_installed_source_files_match=True),
            publisher_scope='moona3k community reimplementation; not Qwen official implementation or endorsement'),
        isolated_requirements=dict(path=str(lock),sha256=sha256(lock)),
        model_id=MODEL_ID,revision=PIN,local_session_path=str(Path(model_dir).resolve()),files=[],repositories=[])
    write_json(output,report)
    try:
        for repo in ('moona3k/mlx-qwen3-asr','QwenLM/Qwen3-ASR'):
            pin=json.loads(request(f'https://api.github.com/repos/{repo}/commits/main'))['sha']
            url=f'https://raw.githubusercontent.com/{repo}/{pin}/LICENSE'
            license_bytes=request(url)
            if b'Apache License' not in license_bytes:
                raise ValueError('Unexpected primary license for '+repo)
            report['repositories'].append(dict(repository=repo,revision=pin,license='Apache-2.0',license_url=url,
                license_sha256=hashlib.sha256(license_bytes).hexdigest(),license_bytes=len(license_bytes),
                scope='Source main snapshot audit; not asserted to equal the installed wheel release commit'))
        info=HfApi(token=False).model_info(MODEL_ID,revision=PIN,files_metadata=True)
        if info.sha != PIN:
            raise ValueError('Official model revision differs from requested pin')
        report['model_license']=dict(hf_card=info.card_data.to_dict().get('license'),
                                    card_url=f'https://huggingface.co/{MODEL_ID}/blob/{PIN}/README.md')
        sources=sorted((item for item in info.siblings if item.rfilename != '.gitattributes'),
                       key=lambda item:(item.rfilename.endswith('.safetensors'),item.rfilename))
        for source in sources:
            path=Path(hf_hub_download(MODEL_ID,source.rfilename,revision=PIN,token=False,local_dir=model_dir))
            actual=sha256(path); expected=source.lfs.sha256 if source.lfs else None
            if path.stat().st_size != source.size or expected is not None and actual != expected:
                raise ValueError('Model file size/SHA mismatch: '+source.rfilename)
            report['files'].append(dict(name=source.rfilename,bytes=path.stat().st_size,sha256=actual,
                expected_lfs_sha256=expected,lfs_sha_verified=expected is not None,
                source_url=f'https://huggingface.co/{MODEL_ID}/resolve/{PIN}/{source.rfilename}'))
            if source.rfilename=='config.json':
                config=json.loads(path.read_text()); thinker=config['thinker_config']
                report['model_config']=dict(architectures=config.get('architectures'),audio_config=thinker['audio_config'],
                    text_config=thinker['text_config'],support_languages=thinker.get('support_languages',config.get('support_languages')))
            if source.rfilename=='preprocessor_config.json':
                report['processor_config']=json.loads(path.read_text())
            if source.rfilename.endswith('.safetensors'):
                # Read only the format header: no array/weight materialization.
                with path.open('rb') as stream:
                    header=json.loads(stream.read(struct.unpack('<Q',stream.read(8))[0]))
                tensors=[(name,value) for name,value in header.items() if name!='__metadata__']
                report['weight_header']=dict(tensor_count=len(tensors),dtypes=sorted({value['dtype'] for _,value in tensors}),
                    audio_tower_tensor_count=sum('audio_tower.' in name for name,_ in tensors),
                    key_prefix_samples=[name for name,_ in tensors[:5]])
            write_json(output,report)
        report.update(status='staged_verified',finished_at=utcnow(),wall_seconds=time.monotonic()-started,
                      model_loaded=False,quality_evaluated=False)
    except BaseException as exc:
        report.update(status='staging_failed',error_type=type(exc).__name__,error=str(exc),finished_at=utcnow())
        write_json(output,report)
        raise
    write_json(output,report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--venv',required=True)
    parser.add_argument('--model-dir',required=True)
    parser.add_argument('--output',default='results/infrastructure/qwen3-asr-0.6b-staging.json')
    parser.add_argument('--lock',default='requirements-mlx-asr.lock.txt')
    report=audit(**vars(parser.parse_args()))
    print(json.dumps({key:report[key] for key in ('status','model_id','revision','wall_seconds')},indent=2))


if __name__=='__main__':
    main()
