"""Download and hash public pinned Whisper-medium assets without importing ML runtimes."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen
from huggingface_hub import HfApi, hf_hub_download
from .io import revision, utcnow, write_json

MODEL_ID = 'openai/whisper-medium'
PIN = 'abdf7c39ab9d0397620ccaea8974cc764cd0953e'
FILES = ('README.md', 'config.json', 'preprocessor_config.json', 'generation_config.json', 'model.safetensors')


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def stage(output='results/infrastructure/whisper-medium-staging.json'):
    started = time.monotonic()
    info = HfApi(token=False).model_info(MODEL_ID, revision=PIN, files_metadata=True)
    if info.sha != PIN:
        raise ValueError('Hub response differs from explicit checkpoint pin')
    siblings = {item.rfilename: item for item in info.siblings}
    report = dict(status='staging', started_at=utcnow(), code_commit=revision(),
        implementation_sha256=sha256(__file__), model_id=MODEL_ID, revision=PIN,
        scope='Download/hash only; no torch/transformers import, model load, audio read or quality measurement',
        files=[], license=dict(hf_card=info.card_data.to_dict().get('license'),
            hf_card_url=f'https://huggingface.co/{MODEL_ID}/blob/{PIN}/README.md',
            interpretation='Preserve the Apache-2.0 HF artifact declaration separately from MIT upstream implementation/model terms; this is provenance, not a legal adjudication.'))
    write_json(output, report)
    try:
        with urlopen(Request('https://api.github.com/repos/openai/whisper/commits/main', headers={'User-Agent': 'ptdialect-research'}), timeout=30) as response:
            upstream_pin = json.load(response)['sha']
        upstream_url = f'https://raw.githubusercontent.com/openai/whisper/{upstream_pin}/LICENSE'
        with urlopen(upstream_url, timeout=30) as response:
            license_bytes = response.read()
        if not license_bytes.startswith(b'MIT License'):
            raise ValueError('Unexpected upstream license; inspect primary source')
        report['license'].update(upstream_license='MIT', upstream_revision=upstream_pin,
            upstream_license_url=upstream_url, upstream_license_bytes=len(license_bytes),
            upstream_license_sha256=hashlib.sha256(license_bytes).hexdigest())
        for name in FILES:
            source = siblings[name]
            path = Path(hf_hub_download(MODEL_ID, name, revision=PIN, token=False))
            actual = sha256(path)
            expected = source.lfs.sha256 if source.lfs else None
            if path.stat().st_size != source.size or expected is not None and actual != expected:
                raise ValueError(f'Size/SHA mismatch for {name}')
            report['files'].append(dict(name=name, bytes=path.stat().st_size, sha256=actual,
                hub_lfs_sha256=expected, lfs_sha_verified=expected is not None,
                source_url=f'https://huggingface.co/{MODEL_ID}/resolve/{PIN}/{name}'))
            if name == 'config.json':
                config = json.loads(path.read_text())
                report['model_config'] = {key: config.get(key) for key in
                    ('architectures', 'model_type', 'd_model', 'encoder_layers', 'decoder_layers', 'num_mel_bins', 'max_source_positions', 'torch_dtype')}
                if config['d_model'] != 1024 or config['num_mel_bins'] != 80:
                    raise ValueError('Unexpected medium architecture dimensions')
            if name == 'preprocessor_config.json':
                config = json.loads(path.read_text())
                report['processor_config'] = {key: config.get(key) for key in
                    ('feature_extractor_type', 'sampling_rate', 'feature_size', 'hop_length', 'chunk_length', 'n_fft', 'padding_value')}
            write_json(output, report)
        report.update(status='staged_verified', feature_width=2048, model_loaded=False,
            quality_evaluated=False, finished_at=utcnow(), wall_seconds=time.monotonic()-started)
    except BaseException as exc:
        report.update(status='staging_failed', error_type=type(exc).__name__, error=str(exc), finished_at=utcnow())
        write_json(output, report)
        raise
    write_json(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='results/infrastructure/whisper-medium-staging.json')
    args = parser.parse_args()
    report = stage(args.output)
    print(json.dumps({key: report[key] for key in ('status', 'model_id', 'revision', 'feature_width', 'wall_seconds')}, indent=2))


if __name__ == '__main__':
    main()
