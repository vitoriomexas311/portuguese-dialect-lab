# D31 allocated ECAPA resource gate and development runs

This prepares the genuine [D31 ECAPA probe](registry/D31.md) after the [dependency/provenance audit](ecapa-feasibility.md). No model forward is authorized by this document. Actual model loading/encoding must wait for a **separate explicit coordinator compute release**, then use `--allocated-cpu` and a nonempty allocation tag. Those flags record process coordination; they are not a security boundary. No fallback encoder or hand-built ECAPA substitute is allowed.

Before any encoder construction, verify offline mode (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`), CPU selection, all existing core constraint versions and the five exact optional versions. Check the original ECAPA repo `speechbrain/spkrec-ecapa-voxceleb`, immutable revision `0f99f2d0ebe89ac095bcc5903c4dd8f72b367286`, against all seven audited file sizes/SHA-256 values through both the pinned snapshot and the normal cached `main` ref. The original YAML pretrainer addresses `main`; therefore both paths must resolve to this same immutable revision. Never edit any cached branch ref, YAML, library source, model version, other model's cache or frozen `features.py`. Missing/mismatched offline files block the run.

Set `features.MODEL_REVISIONS[repo]` to that pin for the entire child operation and restore it afterward. Use the integrated `feature_dispatch.build_features` ECAPA path, so identity includes SpeechBrain 1.1.2, TorchAudio 2.11.1 and the dispatcher helper SHA in addition to unchanged core feature identity. Metadata-only identity probing must not instantiate a model. Save core/optional versions, model file checks, source/protocol/dispatcher/feature identities and allocation tag in aggregate evidence. Actual weights and embeddings remain private.

The **smoke** selects exactly two labeled TRAIN clips from the fixed national benchmark: one per broad variety, prefer largest cropped duration up to ten seconds, deterministic ID tie-break. Select from the original seed-42, 150-per-label capped, .8-group labeled subset; no pool/dev/test clip is a smoke input. Sanitize extractor records to inference fields, use mono 16-kHz/first ten seconds through the existing pipeline, CPU only, four Torch threads and one BLAS thread. A fresh dedicated private smoke-cache directory ensures two genuine uncached encodings. Require exactly `(2,192)` finite output, exactly two computed rows, positive real model-load/inference/audio-duration measurements and expected optional-package identity. This resource/shape check is **not** dialect quality, ASR, speaker verification or a primary detector result.

An independent parent process supervises the child using a monotonic **300-second whole-operation deadline** and a **10-GiB sampled descendant-RSS guard**. Kill its process group on violation; record actual failure/timeout. The worker also reports its native `ru_maxrss` peak; either peak at/above the limit fails the gate. Sampling cannot prove no transient RSS peak was missed, and native peak excludes subprocesses. No GPU model placement, ASR decoding or second speech-model job is allowed.

Only after a passed genuine smoke, forecast both development extractions conservatively. Reconstruct original fine-region and national seed-42/.8/cap150/50 rows (including each runner's unused train pool for extraction), sum cropped manifest durations, assume no shared cache hits, and estimate `2 * (2 * observed_load_seconds + observed_inference_RTF * combined_audio_seconds) + 0.05 * combined_rows + 20`. The multiplier and I/O/head allowances are fixed planning allowances, not measured latency. Permit full commands only if this estimate is at most **1,800 seconds** and smoke time/memory/shape/identity checks pass. A two-clip estimate is uncertain; a failed forecast is a resource block, not a quality result. The coordinator may allocate fewer jobs than the helper permits.

Full commands use unchanged standard `runner.experiment` D31 recipes: frozen ECAPA 192-vector features, train-only StandardScaler and balanced logistic head, C=1, seed42, ten-second condition, 150 train/50 dev clips per label, .8 speaker-group labeled fraction, fit cap300s, bootstrap0. Fine-region uses `--allow-exploratory` semantics, national primary eligibility stays unchanged. There is no regularization/model change, reference-text feature, new split or sealed test access. The wrapper requires exactly the predeclared cohort/train/eval digests, same smoke model/optional/dispatcher identity, and a passed forecast before a full run. Each full command has an independent 1,800-second/10-GiB watchdog; record runner status and original result path without converting partial failures into scores.

Run these only after integration and the explicit compute release; replace the allocation tag and passed smoke evidence path with the actual recorded values:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PTDIALECT_DEVICE=cpu \
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=src \
.venv/bin/python -m ptdialect.ecapa_study smoke --allocated-cpu --allocation-tag ROOT_ALLOCATION

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PTDIALECT_DEVICE=cpu \
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=src \
.venv/bin/python -m ptdialect.ecapa_study fine --allocated-cpu --allocation-tag ROOT_ALLOCATION \
  --smoke-evidence results/infrastructure/ecapa-smoke-RECORDED.json

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PTDIALECT_DEVICE=cpu \
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=src \
.venv/bin/python -m ptdialect.ecapa_study national --allocated-cpu --allocation-tag ROOT_ALLOCATION \
  --smoke-evidence results/infrastructure/ecapa-smoke-RECORDED.json
```

`preflight` performs only package/cache/cohort/identity checks, without importing a speech model or requiring an allocation. Do not interpret that as a passed resource gate. No real smoke or full result existed when this source/protocol was declared.
