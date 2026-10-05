# D11 checkpoint variants: scoped configuration and gated compute

This adaptive extension was declared after observing the small Whisper encoder's regional validation limitations. It is the **same D11 frozen encoder plus logistic probe method**, with a different pretrained checkpoint. It does not add a new independent method or a new dialect label. All checkpoint variants compete within D11; the best matched validation configuration supplies that method's single point. Repeated validation selection is adaptive and is not independent final assessment.

## Exact supported identities

| CLI value (full model ID) | Encoder channels | Mean/std feature width | Model input |
|---|---:|---:|---|
| `openai/whisper-small` | 768 | 1,536 | checkpoint processor |
| `openai/whisper-medium` | 1,024 | 2,048 | checkpoint processor |
| `openai/whisper-large-v3` | 1,280 | 2,560 | checkpoint processor, including its 128 Mel channels |

Sources: official Hugging Face [small configuration](https://huggingface.co/openai/whisper-small/blob/main/config.json), [medium configuration](https://huggingface.co/openai/whisper-medium/blob/main/config.json), [large-v3 configuration](https://huggingface.co/openai/whisper-large-v3/blob/main/config.json), [Whisper repository and MIT license](https://github.com/openai/whisper). The HF medium artifact declares Apache-2.0 separately from the upstream MIT license; preserve both in the [pinned staging audit](whisper-medium-staging.md). Model IDs resolve to immutable checkpoint commits in the existing extractor. The decoder is loaded by the current `WhisperModel` loader but is not run or trained for D11. Larger decoder weights therefore still contribute to memory/load cost. This is a frozen representation comparison, not ASR fine-tuning.

The extractor still applies the same audio duration cap, thirty-second processor padding and valid-duration encoder-frame prefix before mean/std pooling. Feature dimensions follow the chosen checkpoint. The logistic objective, train-only scaler, cohort, labeled fraction and validation metric remain fixed unless an explicitly recorded C override says otherwise. `large-v3` is not a multilingual language-token substitute for regional ground truth.

## Scope, cache and artifact safeguards

`model_variants.scoped_feature_models` temporarily replaces only the Whisper model ID and width and restores the original map objects, their contents, revision pins and duration after success or exception. Use is serialized inside a process; global maps are not a thread-safe per-request serving interface. Separate worker processes are the supported concurrency boundary. No `features.py` edits, cache deletion or disguised source replacement is needed.

Existing cache identity contains model ID, immutable revision, device, duration, package versions and extractor SHA. Therefore medium/large rows cannot collide with small rows. The result and detector artifact additionally retain `feature_model_overrides`, override-helper SHA and training code commit; numeric artifact width is checked on inference. The helper hash is supplementary provenance, not a cache key, because the changed model identity already enters the cache key.

Inference enters the artifact's override context **before** checking required model pins, then restores state on all exit paths. An old artifact without overrides continues to use the small default. Checkpoint overrides are accepted only for D11's standalone Whisper feature, not a fusion whose block layout was defined for small Whisper. Frozen selection records the exact selected override, helper SHA and revisions. Final evaluation rejects a checkpoint/helper mismatch before feature extraction and reinstates selected checkpoint pins. Changing a checkpoint after reading test results is not allowed.

## CPU throughput gate before a scored run

No larger checkpoint score is asserted by implementing these controls. The coordinator must allocate the sole substantial-model slot. Probe exactly two already authorized **training** clips, at most ten seconds each, under the intended CPU/thread setting. Save model ID/revision, implementation/helper hashes, feature widths, actual audio seconds, uncached inference time, model-load time and peak process RSS. A two-row pilot is not a qualifying deployment-cost benchmark.

Stop the pilot at five minutes or if peak process memory exceeds ten GiB. Estimate remaining cohort inference from processed audio seconds, report the uncertainty of extrapolating from only two clips, and allocate a full run only if the estimate fits the remaining campaign budget. On this 16 GiB Mac, medium is the first candidate; large-v3 requires a separate memory/time gate. A failed gate is `timed_out`/`deferred`, not a completed trained method or a zero score. Avoid parallel encoders/ASR and do not read held-out test audio for the pilot.

After code integration and explicit compute allocation:

```sh
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 ptdialect experiment \
  .artifacts/data/benchmark-regional.jsonl D11 --allow-exploratory \
  --seed 42 --duration 10 --split dev --whisper-model openai/whisper-medium
```

This full-cohort command follows the pilot; it is not the two-clip gate itself. Preserve the small baseline's JSON/artifact. Compare only matching training/evaluation digests, label sets and conditions. Cost collection now retains each exact identity separately. Freeze and cohort plots request exact run identities; an unmeasured medium/large identity stays **unknown**, never inheriting small-model timing. The legacy name-only cost accessor remains a descriptive summary and must not choose model variants by speed.
