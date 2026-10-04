# Genuine phone recognition for D23

`ptdialect.phones.PhoneAdapter` loads the pinned `facebook/wav2vec2-lv-60-espeak-cv-ft` acoustic CTC model. It turns waveform samples into greedy phone-token predictions. The [official checkpoint card](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft) declares Apache-2.0 and describes multilingual phonetic output. The [primary paper](https://arxiv.org/html/2109.11680), Table 1 and Appendix A, includes Portuguese in the Common Voice training languages. This supports testing Portuguese audio; it establishes no per-dialect phone error rate or 30-dialect coverage.

The recognizer's own pretraining/fine-tuning labels included phonemized text, as described by its authors. Our inference path takes **audio only** and never phonemizes a manifest transcript. `Wav2Vec2PhonemeCTCTokenizer` is loaded with `do_phonemize=False`: it decodes predicted CTC IDs without initializing a G2P backend. No reference transcript or dialect label is passed to the decoder.

`annotate_audio_hypotheses(records, out_dir, kind='phones', device='cpu')` creates a local manifest with `phones` and immutable `phones_provenance`. It can also generate genuine Whisper hypotheses with `kind='asr_text'`. It processes the same first-ten-second/segment condition as feature extraction. Hash keys contain audio bytes, segment offsets, model revision, source hash, device and decoding condition. Hypotheses remain machine predictions, not ground truth.

The output manifest preserves existing references for later scoring and therefore stays under `.artifacts/`; do not commit it without redistribution clearance. A fresh output directory is required unless `--resume` is explicit. Verified per-record content caches survive interruption; whole output manifests replace atomically after completion. `--cache-dir` supports reuse across screening cohorts, and `--revision` pins an immutable generator commit. See [the exact screening job plan](hypothesis-screening.md).

The existing D23 feature consumes genuine `phones` strings and fits its n-gram vocabulary on training rows only. Missing/empty recognizer hypotheses block affected records; do not replace them with transcript-to-phone conversion. Language-specific normalization or lexicon mapping would be a separate declared experiment.

Validation so far is limited to Python compilation and loading/decoding the tokenizer without a phonemizer. No new acoustic model run or Portuguese phone-quality result is claimed by adding this module. A substantial model job must be allocated before real inference.
