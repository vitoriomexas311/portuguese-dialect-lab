# Experimental generic Qwen MLX ASR study

This adds an ASR backend candidate, not a dialect method count. It has not been loaded, resource-gated or scored by implementing these modules. [Audited Qwen assets/runtime](qwen-mlx-candidate.md) and [staging evidence](../../results/infrastructure/qwen3-asr-0.6b-staging.json) remain prerequisites. The community runtime is separate from Qwen's official implementation. The unchanged D37 worker/feature/dispatcher sources preserve their feature cache identities.

`mlx_asr_runtime.py` is a separate standalone process. It imports the shared metadata/hash helpers but verifies the exact runtime descriptor and every pinned official model file before importing MLX or creating a session. It constructs one `Session(model=verified_local_directory,tokenizer_model=that_directory,dtype=float16)` for the batch, explicitly selects the Metal device, and uses a fresh `session.transcribe` call for each independent utterance. It retains model/tokenizer ownership across calls; preceding hypotheses never become context.

Every call fixes `language='Portuguese'`, empty context, `max_new_tokens=256`, no timestamps, no diarization and returned chunk/termination metadata. There is no dialect prompt or English translation capability. The generation cap can truncate unusually dense speech; `truncated`/`finish_reason` are saved and summarized rather than interpreting an incomplete transcript as complete. Outputs on silence/noise can still hallucinate; no correctness follows from successful termination.

The core adapter accepts only ID, local path, known duration and optional segment bounds. It rejects labels, references and descriptive geography before runtime inspection. Audio uses the established core segment/mono/resampling function. Actual header bounds above30s are rejected before reading/cropping; the worker requires finite mono float32 canonical16kHz arrays <=30s. Full-file continuous-speech handling would need a separate explicit chunking protocol. A metadata duration below30s cannot authorize silently truncating a longer file.

The worker uses offline flags and immutable local files. Model ID/revision, weight/file digests, released package/tree SHA, all isolated versions, source/helper hashes, frontend source, decoding settings and device are retained. The runtime has a64-character wheel/tree SHA identity: it is **not** forged into a40-character Git `source_revision`, nor wired into an existing frozen pipeline policy. Future promotion requires explicit policy/runtime validation changes and held-out evaluation.

Private output files and progress survive per utterance. Cached predictions are keyed by the full identity, audio hash, segment and record ID; changed decoding/runtime/source produces a different key. A batch timeout preserves completed private hypotheses, but an incomplete cohort has no aggregate quality score. The watchdog kills the process group at300s for smoke or2700s for development, or sampled RSS above10GiB; the worker also checks Metal allocator peak after load/decode. RSS is sampled every0.25s, so transient peaks/descendants are not fully measured. Source checks and canonical audio preparation occur outside the worker timer; total adapter/study time is separately reported. Synchronized inference includes native frontend/generation, excluding model loading and waveform preparation.

## Allocated resource smoke, then matched development only

Run only after coordinator integration and release of the substantial-model slot:

```sh
PYTHONPATH=src .venv/bin/python -m ptdialect.qwen_asr_study \
  --manifest .artifacts/data/benchmark.jsonl --mode smoke
```

Smoke chooses two longest eligible3–10s **training** clips. Successful execution yields `smoke_passed`, never a development quality score. After a healthy resource/termination review and another allocation:

```sh
PYTHONPATH=src .venv/bin/python -m ptdialect.qwen_asr_study \
  --manifest .artifacts/data/benchmark.jsonl --mode dev --limit-per-label 50
```

Development uses the same `balanced_subset` selection and3–10s filter as native `asr_study.run`. Compare only exact evaluation digests, label/reference scope and conditions against saved Whisper/Parakeet evidence; different cohort averages cannot establish superiority. Reference-backed output uses the existing `asr_metrics`: corpus raw/normalized WER/CER and equal-speaker-then-label normalized WER. Public JSON contains aggregate/edit metadata and runtime provenance; raw references, hypotheses and chunk text remain under ignored private artifacts. No sealed-test mode, translation backend or pipeline-selection mutation exists in this candidate.

Four new controls use fabricated metadata, short synthetic audio and dummy sessions/workers. They verify independent generic calls, reference/test/actual-length guards, durable ordered cache reuse and private-only transcripts with complete-cohort scoring. These controls are orchestration evidence, not real Qwen accuracy or hardware compatibility evidence.
