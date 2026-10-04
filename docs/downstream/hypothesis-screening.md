# Reproducible machine hypotheses for the frozen screening pools

The remaining D21/D22/D25/D26 methods consume generic Whisper-small machine Portuguese text; D23 consumes genuine audio-derived multilingual CTC phone tokens. These are inference features, never the reference `text` field. No training or development label is supplied as a decoder prompt. This job adds no new method or dialect coverage claim.

The requests are `.artifacts/data/screening-requests-national.jsonl` (379 rows: 300 train, 79 development) and `screening-requests-regional.jsonl` (558 rows: 416 train, 142 development). There are 46 shared clip IDs. The `--screening-only` guard refuses all other split names, including sealed test; CoVoST and final detector test manifests are excluded. The screening request files and every hypothesis/cache remain private local artifacts.

## Generator identities and limitations

| Feature | Checkpoint | Immutable revision | License recorded by checkpoint card |
|---|---|---|---|
| Portuguese ASR hypothesis | openai/whisper-small | `973afd24965f72e36ca33b3055d56a652f456b4d` | Apache-2.0 on HF card |
| Acoustic phone hypothesis | facebook/wav2vec2-lv-60-espeak-cv-ft | `ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4` | Apache-2.0 |

Primary checkpoint cards: [Whisper-small](https://huggingface.co/openai/whisper-small/blob/973afd24965f72e36ca33b3055d56a652f456b4d/README.md), [phone CTC](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft/blob/ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4/README.md). The [original OpenAI implementation](https://github.com/openai/whisper/blob/main/LICENSE) uses MIT; record this distinction rather than copying a code license onto a converted artifact. Attribution/source/license records must accompany later artifact redistribution. WavLM's separate linked CC-BY-SA-3.0 checkpoint license still applies to multi-encoder experiments; this hypothesis job does not load WavLM.

The phone card calls for 16 kHz input and phonetic-label output, not words. [The associated primary paper](https://arxiv.org/abs/2109.11680) includes Portuguese training. The recognizer may make phone errors; its accuracy by Portuguese dialect is unmeasured. `do_phonemize=False` disables inference-time transcript G2P. Phone n-grams split predicted tokens on whitespace and retain IPA marks. Corpus overlap with the recognizers' pretraining/fine-tuning data is not fully auditable; do not call this a pretraining-disjoint test. Common Voice sentence/source correlations and Whisper's possible hallucinated words also remain confounds.

Torch inference uses CPU because this machine's Torch MPS encoder probe crashed natively; working whisper.cpp Metal is a different runtime and is not silently substituted for training hypotheses. Whisper is pinned to Portuguese transcription, greedy decoding, no dialect prompt, no sampling, maximum 256 generated tokens. The same first <=10 s mono16k segment loader as detector features runs before either decoder. Maximum token generation can limit a pathological output; this is not full-recording ASR quality evaluation.

## Cache and failure behavior

`--revision` accepts only a full immutable commit SHA. The resolved identity is checked before loading and again against the loaded adapter. `--cache-dir` permits reuse between national and regional jobs. Keys use actual audio-file SHA256, segment start/end, decoder model/revision, device/float32/decoding condition, generator and decoder source hashes, the audio-loader function hash, and relevant package versions. No label, reference transcript, record ID or output path enters the key. A declared audio checksum must match the bytes being decoded. Cached identity and string type are validated before reuse. Cache writes are atomic; per-record completed caches survive interruptions. Whole manifests are replaced only after the complete iteration. `--resume` explicitly permits regeneration from verified caches. Fully cached runs resolve Hub metadata but do not load neural weights.

Real empty/whitespace decoded strings are retained verbatim and counted in reports; neither reference text, a sentinel word, transcript G2P, retries selected for attractive predictions, nor row dropping repairs them. Current text feature extraction rejects empty strings, so any nonzero count is a documented blocker pending a declared genuine-empty handling change. This preparation leaves `features.py` untouched and preserves existing audio cache identities. Train-only vectorizers must remain fit only on training rows; an all-empty training vocabulary cannot support a lexical model. Vocabulary coverage/errors on development rows must not refit a vectorizer.

`hypothesis_jobs.merge` copies only the chosen hypothesis and its provenance back into the canonical benchmark, preserving truth and splits. For this campaign both frozen requests contain whole clips with no segment bounds, so its existing audio checksum/duration guard applies. A future segmented campaign needs merge validation of start/end as well: never reuse a whole-record hypothesis merely because its file checksum is equal.

## Sequential commands after compute allocation

Run from the integrated main repository and record its commit. Use the shared `.venv`; never run the four commands in parallel. No models were loaded during job preparation. Every command's adapter closes before the next command starts. Read the first completed checkpoint to decide whether a timed ten-clip gate is needed before extending a long run.

```sh
PYTHONPATH=src .venv/bin/python -m ptdialect.phones .artifacts/data/screening-requests-national.jsonl .artifacts/hypotheses/national-whisper-small --kind asr_text --asr whisper-small --revision 973afd24965f72e36ca33b3055d56a652f456b4d --device cpu --screening-only --cache-dir .artifacts/hypotheses/shared-cache --resume
PYTHONPATH=src .venv/bin/python -m ptdialect.phones .artifacts/data/screening-requests-regional.jsonl .artifacts/hypotheses/regional-whisper-small --kind asr_text --asr whisper-small --revision 973afd24965f72e36ca33b3055d56a652f456b4d --device cpu --screening-only --cache-dir .artifacts/hypotheses/shared-cache --resume
PYTHONPATH=src .venv/bin/python -m ptdialect.phones .artifacts/data/screening-requests-national.jsonl .artifacts/hypotheses/national-phone-ctc --kind phones --revision ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4 --device cpu --screening-only --cache-dir .artifacts/hypotheses/shared-cache --resume
PYTHONPATH=src .venv/bin/python -m ptdialect.phones .artifacts/data/screening-requests-regional.jsonl .artifacts/hypotheses/regional-phone-ctc --kind phones --revision ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4 --device cpu --screening-only --cache-dir .artifacts/hypotheses/shared-cache --resume
```

After each pair, merge ASR then phones into the matching canonical benchmark using the root-owned `ptdialect.hypothesis_jobs merge` CLI and score only the existing requested screening pools. Preserve all previous experiment evidence. Enriched full manifests legitimately retain untouched test rows without machine features: screening's train/development subset is selected before feature building. Do not decode sealed rows to fill those fields.

## Time budget and evidence

Existing `results/infrastructure/feature-costs.json` explicitly marks ASR recognition/decoding time unmeasured. Its Whisper encoder timing and the native Metal probes are not Torch decoder throughput measurements. National requests total 30.81 input minutes; regional requests total 43.43 minutes, before reuse of their overlap. A full-run ETA therefore requires an actual ten-clip Torch ASR measurement under the final code/device; add load time separately, multiply measured per-clip inference by cache misses, and reserve headroom for longer decoded outputs and thermal variation. Phone CTC requires its own timed gate. Do not spend the remaining research window on an unbounded greedy-decoding assumption.

Four persisted mock controls verify reference/label-independent cache reuse, retention/counting of real empty predictions, model/segment cache separation, checksum and sealed-split guards, rejection of mutable revisions, tamper rejection and balanced model open/close lifecycle. These are infrastructure controls only; no ASR WER, phone error rate, dialect score or new speech-model throughput was measured by preparation.
