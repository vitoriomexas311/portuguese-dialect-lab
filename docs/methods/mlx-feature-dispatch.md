# Isolated MLX feature dispatch and D37 controls

The `feature_dispatch.build_features(records,name,cache_dir)` facade routes `qwen_encoder` to the new isolated backend and forwards established names to the unchanged extractor. `runner` uses the facade for both fit/evaluation features and development calibration; `inference` uses it for label-free audio. No `features.py`, LoRA, ASR decoder or phone-recognizer source is edited, so historical feature cache source identities remain intact.

The ECAPA-only branch scopes a temporary identity hook that appends installed SpeechBrain/TorchAudio versions plus dispatch-helper SHA before the original extractor computes cache keys. It restores the original function even on failure and retains the same root cache/event path. No other existing feature gains those optional-package fields. Like the repository's scoped model map, this hook is serialized inside a process, not a thread-safe per-request serving API.

## Qwen identity and process boundary

The backend requires the [verified staging audit](../../results/infrastructure/qwen3-asr-0.6b-staging.json), local assets and isolated MLX environment. Defaults are rooted at the run working directory; optional `PTDIALECT_MLX_VENV`, `PTDIALECT_QWEN_MODEL_DIR` and `PTDIALECT_QWEN_AUDIT` point to explicit local alternatives. It accepts the audited official revision only, never resolves a current Hub default, and uses offline flags. Package description reads `importlib.metadata` and source files without importing MLX. Source-tree SHA must match the independently verified0.4.4 wheel; mlx/mlx-metal must remain0.32.5.

Identity includes original audio SHA, segment boundaries, duration, official ID/revision/weight SHA and all staged-file digest; isolated package versions/source hashes/Python/platform; wrapper/worker/dispatcher hashes; native pooling/frontend definition; and the original core waveform extractor SHA/package versions. Metadata identities accompany every cache event, including all-hit runs. A changed source/runtime/model gets different cache keys. Before actual load, the worker rehashes every local model asset and checks its runtime descriptor again.

Core audio preparation uses `features._audio`, preserving established segment selection, mono averaging and resampling. It passes finite float32 arrays via private ignored temporary files. The subprocess job contains only ID, canonical waveform path and output path per record. Both layers reject descriptive labels/references/geography. The worker uses `load_model(local_directory,dtype=float16)` directly, not the package's global model-holder cache; after loading it retains `audio_tower` and drops decoder ownership. This avoids executing the text model but does not remove peak full-model load cost. No transcript tokenizer or language label is used in detector features.

MLX evaluation and synchronization complete before timing stops and before NumPy pooling. Valid output lengths exclude padding; invalid lengths/nonfinite states fail. Each completed vector is written atomically, then progress JSON records its ID, valid token count, audio duration and inference time. On a timeout/crash the parent salvages verified completed vectors into the permanent identity-keyed cache, appends a failed event and raises; a partial batch never produces a scored head. Later runs can reuse completed rows. The subprocess exits before CPU fitting or subsequent ASR loads.

## Resource gate and reproduction

After coordinator releases the sole substantial-model slot, run from integrated main:

```sh
PYTHONPATH=src .venv/bin/python -m ptdialect.mlx_features \
  --manifest .artifacts/data/benchmark-regional.jsonl \
  --output results/infrastructure/qwen-encoder-probe.json \
  --cache .artifacts/features
```

This pilot selects two longest up-to10s training clips, removes metadata with the runner's sanitizer and requires two genuinely uncached2,048-value rows. It reads no development/test audio and reports no classification score. Worker wall cap is300s; normal full extraction has a2700s cap. The parent samples worker RSS every0.25s, killing its group above10GiB, and the worker checks Metal allocator peak against10GiB after load/inference. Sampled RSS and allocator peak are separate, overlapping measures; transient RSS peaks between samples and extra descendants are not measured. Canonical audio preparation and descriptor preflight occur outside the worker timer, and complete pilot wall time is reported separately.

The report preserves actual cache identities/keys, model load, synchronized frontend/encoder/pooling time, audio seconds, guards and projected full train/dev extraction by row count and audio duration. Two clips give an allocation estimate, not a latency distribution or memory proof for long batches. A failure is `probe_failed` or `timed_out`; only actual success is `probe_passed`, still without a dialect score. Initial D37 conditions are whole seconds1–10; a30-second request fails explicitly rather than silently recapping a mislabeled condition.

`inference._pinning` demands the saved official Qwen model ID/pin even when generic unpinned operation is requested. Frozen selection already retains event-derived revisions; the facade consumes that restored map. Current cost tables were qualified for CPU10s measurements, so MLX device cost remains unknown under that policy until separately measured and explicitly qualified. It never inherits a same-width Whisper cost.

Six new mocked controls cover valid-token pooling, exact legacy forwarding/ECAPA scope restoration, metadata and pin rejection, frozen-pin forwarding/primary count, cache order/reuse and partial-timeout durability. An inference-runtime provenance control verifies isolated rather than core versions. Together with47 existing controls,54 passed without model imports or downloads. A real speech gate remains necessary.
