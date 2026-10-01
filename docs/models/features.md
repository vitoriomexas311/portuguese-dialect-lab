# Feature extraction contract

`build_features(records, name, cache_dir)` returns `(array, record_ids)` in input order. Duplicate IDs, malformed audio, missing genuine hypotheses, unavailable dependencies, and incompatible cache shapes raise errors. The manifest `label`, `text`, and `english` fields never enter features. Audio, features and model weights stay outside Git.

Every representation uses the first **10 seconds** of each supplied recording, mono-averaged and resampled to 16 kHz. Comparisons must use the same recordings and duration condition. Audio is not peak normalized. Encoder models are frozen in evaluation mode. The default device is CPU; `PTDIALECT_DEVICE=mps` explicitly enables an independently smoke-tested MPS path.

| Feature | Width / construction |
|---|---|
| mfcc | 140: 20 MFCCs with mean/std/10th/50th/90th percentiles, plus delta means/stds |
| prosody | 34: five statistics each of log-YIN pitch on energy-active frames, RMS, ZCR, centroid, bandwidth and rolloff; energy-active fraction, inactive fraction, active-frame duration and total duration |
| acoustic | 174: MFCC and prosody concatenation |
| logmel | 8,192: 64 mel bins by 128 equal-time mean-pooled frames, flattened mel-major |
| wav2vec2 | 1,536: temporal mean/std of facebook/wav2vec2-base encoder |
| xlsr_mean | 1,024: temporal mean of XLS-R-300M encoder |
| xlsr | 2,048: temporal mean/std of facebook/wav2vec2-xls-r-300m encoder |
| xlsr_layers | 4,096: last four XLSR hidden-layer means concatenated |
| xlsr_sequence | 32,768: last XLSR hidden states pooled to 32 temporal bins, flattened time-major |
| wavlm / hubert | 1,536 each: temporal mean/std, microsoft/wavlm-base-plus or facebook/hubert-base-ls960 |
| whisper | 1,536: openai/whisper-small encoder mean/std; padded encoder frames excluded |
| ecapa | 192: speechbrain/spkrec-ecapa-voxceleb embedding, optional SpeechBrain dependency |
| acoustic_xlsr | blocks 174 + 2,048 |
| multi_encoder | blocks XLSR 2,048 + WavLM 1,536 + Whisper 1,536 |
| text_char / text_word | Raw 1D object strings from `asr_text`; vectorization belongs inside train-fitted estimator |
| phone_ngram | Raw genuine recognizer output in `phones`; unavailable without that field, no reference G2P substitute |
| acoustic_text | Object matrix: 174 numeric acoustic columns followed by one raw `asr_text` column |

YIN plus energy activity is a heuristic acoustic measurement, not a linguistic voicing reference. No normalization, TF-IDF vocabulary, feature selection, PCA or k-means is fitted during extraction. Fit these only on training rows. Unit n-gram methods must learn their acoustic quantizer on training temporal features.

Cache keys include SHA-256 of the complete audio file, extractor source hash, package versions, preprocessing condition, feature name and resolved model commit SHA. Metadata sidecars identify models without exposing reference labels. Corrupt caches fail loudly. Feature calls serialize extraction through a file lock and dispose a frozen encoder before loading a subsequent encoder. `events.jsonl` records timing and cache hits; cache-hit timing is not an inference benchmark.

## Primary model references

- [Wav2Vec2 base](https://huggingface.co/facebook/wav2vec2-base), [XLS-R-300M](https://huggingface.co/facebook/wav2vec2-xls-r-300m), [HuBERT base](https://huggingface.co/facebook/hubert-base-ls960): pin exact cards and revisions in a run; related checkpoints differ in pretraining and supervised adaptation.
- [WavLM base plus](https://huggingface.co/microsoft/wavlm-base-plus).
- [Whisper](https://github.com/openai/whisper): Portuguese has a single language token; regional classification is learned by our experimental heads.
- [SpeechBrain ECAPA](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb): speaker embedding is an experimental representation and can encode speaker identity, so speaker-group separation is essential.

Published generic model accuracy does not establish Portuguese dialect accuracy. This document is an implementation description, not experimental evidence.
