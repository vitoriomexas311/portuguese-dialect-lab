"""Stage a fixed continuous public-domain narration window for functional QA.

No dialect, Portuguese transcript or English gold label is assigned. This audio
cannot produce an accuracy measurement or influence any model selection.
"""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

import soundfile as sf
from ptdialect.io import revision, utcnow, write_json

ITEM = 'os_lusiadas_0908_librivox'
NAME = 'lusiadas_01_camoes_64kb.mp3'
CATALOG = 'https://librivox.org/os-lusiadas-by-luis-vaz-de-camoes/'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequential', action='store_true', help='Preserve v1 and avoid MP3 random-seek decoder priming')
    args = parser.parse_args()
    root = Path('.artifacts/data/functional-librivox')
    root.mkdir(parents=True, exist_ok=True)
    evidence = Path('results/data/functional-librivox-sequential.json' if args.sequential
                    else 'results/data/functional-librivox.json')
    if evidence.exists():
        raise FileExistsError('Preserve the staged functional fixture and its evidence')
    with urllib.request.urlopen('https://archive.org/metadata/' + ITEM, timeout=30) as response:
        metadata = json.load(response)
    entry = next(f for f in metadata['files'] if f['name'] == NAME)
    if int(entry['size']) > 30 * 1024**2:
        raise ValueError('Unexpected asset exceeds30MiB staging budget')
    source = root / NAME
    url = 'https://archive.org/download/' + ITEM + '/' + NAME
    if not source.exists():
        temporary = source.with_suffix('.download')
        with urllib.request.urlopen(url, timeout=30) as response, temporary.open('wb') as target:
            while data := response.read(1024**2):
                target.write(data)
                if target.tell() > 30 * 1024**2:
                    raise ValueError('Download exceeded declared staging cap')
        temporary.replace(source)
    raw = source.read_bytes()
    if len(raw) != int(entry['size']) or hashlib.md5(raw).hexdigest() != entry['md5']:
        raise ValueError('Downloaded asset differs from upstream size/MD5 metadata')
    info = sf.info(source)
    # Fixed before any model output: avoid the opening announcement, preserve
    # continuous real audio, and exercise three30s inference chunks without
    # concatenating utterances or claiming long-form reference quality.
    offset, duration = 120, 65
    with sf.SoundFile(source) as audio:
        if args.sequential:
            prefix = audio.read((offset + duration) * audio.samplerate, dtype='float32', always_2d=True)
            samples = prefix[offset * audio.samplerate:]
        else:
            audio.seek(offset * audio.samplerate)
            samples = audio.read(duration * audio.samplerate, dtype='float32', always_2d=True)
    if len(samples) != duration * info.samplerate:
        raise ValueError('Source cannot supply the exact fixed continuous window')
    clip = root / ('continuous-120s-185s-sequential.wav' if args.sequential else 'continuous-120s-185s.wav')
    sf.write(clip, samples, info.samplerate, subtype='PCM_16')
    write_json(evidence, dict(schema='functional-continuous-audio-fixture-v1', created_at=utcnow(),
        code_commit=revision(), source_catalog=CATALOG, source_item='https://archive.org/details/' + ITEM,
        source_url=url, source_path=str(source), source_sha256=hashlib.sha256(raw).hexdigest(),
        upstream_size=int(entry['size']), upstream_md5=entry['md5'], source_header_seconds=info.duration,
        license='LibriVox catalog states recordings are public domain in the USA; Internet Archive marks this item Public Domain.',
        attribution='Os Lusíadas, Luís Vaz de Camões; narrator zaaf; LibriVox2009 recording',
        window_start_seconds=offset, window_end_seconds=offset + duration, path=str(clip),
        audio_sha256=hashlib.sha256(clip.read_bytes()).hexdigest(), duration_seconds=duration,
        sample_rate=info.samplerate, channels=info.channels, continuous_source=True,
        preparation='Sequential decode from source start then exact sample slice' if args.sequential else 'MP3 random seek then65s decode; warning recorded separately',
        dialect_ground_truth=None, portuguese_reference=None, english_reference=None,
        purpose='Functional full-coverage/timestamp/actual-runtime QA only; no accuracy or community coverage evidence',
        selection='Fixed120–185s continuous source window before model output; no concatenation/selection by quality'))
    print(evidence)


if __name__ == '__main__':
    main()
