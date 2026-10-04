# Native adapters for selected end-to-end pipelines

`NativeWhisperAdapter` and `NativeParakeetAdapter` expose `transcribe(audio, prompt=None) -> str`, `close()`, `identity`, and `load_seconds`, matching the orchestration interface of the Python ASR adapter. They are explicit native candidates; no failed native call falls back to Torch or another ASR architecture.

```python
from ptdialect.native_adapters import create_native_adapter

adapter = create_native_adapter({
    'backend': 'whisper.cpp', 'model': 'medium',
    'device': 'metal', 'beam_size': 5,
})
try:
    text = adapter.transcribe(mono_float_waveform_at_16000_hz)
finally:
    adapter.close()
```

The alternative whitelist is `{'backend': 'nemo', 'model': 'parakeet', 'device': 'metal'}`. Supported common fields are `task`, `pins` and `timeout_seconds`; only Whisper accepts `beam_size`. Unknown fields/backends/models are rejected rather than interpreted approximately. Whisper accepts transcription or direct English speech translation with a non-turbo model. Parakeet rejects both dialect prompts and direct translation. Any Whisper prompt is an explicit experiment/policy input, not automatic validation of conditioning.

## Checkpoint and runtime pins

Constructors call the existing pinned runtime/model validators, including complete staged-weight hashes. No adapter downloads weights automatically. A frozen candidate may provide:

```python
'pins': {
    'model_id': 'the exact model repository',
    'revision': 'the exact model repository revision',
    'sha256': 'the exact complete native weight-file hash',
    'source_revision': 'the exact native runtime source revision',
}
```

If supplied, all four keys must match actual validated identities. The default without a `pins` dictionary still uses the hardcoded audited wrapper registry; it does not resolve arbitrary current weights. A completed call is checked again against the constructor's model/source/binary/shared-library identities. A requested Metal call must carry the native wrapper's verified GPU-execution evidence; a CPU fallback does not become a successful Metal adapter result.

`identity` includes the native backend, model/runtime metadata, task, device and beam size, plus identity-validation time. `load_seconds` is **None**: construction validates local files but does not load a neural model. Each `transcribe` call lazily starts a fresh native process/model context, and its measured subprocess time includes loading. This interface does not claim a persistent in-memory model or free initialization.

## Audio, lifecycle and local evidence

Input must be a nonempty one-dimensional floating NumPy array, finite before and after float32 conversion, sampled by the caller at 16 kHz, with at most 480,000 samples (thirty seconds). Integers, matrices, nonfinite audio and longer inputs fail before a model job. The adapter never truncates or infers a different sample rate.

For each call it creates a private UUID directory under gitignored `.artifacts/native-adapters/`. It writes a **FLOAT WAV** working copy; the existing native wrapper then performs mono/16 kHz PCM16 conversion once. The float32 waveform hash and sample count are recorded. No reference transcript or dialect label enters the adapter.

Calls are synchronous and serialized per object. The native wrapper returns only after its process exits, including process-group termination on timeout. `close()` waits for an in-flight call, marks the object closed, and retains every working file, native report/log and `adapter-call.json`. It does not delete evidence. A closed adapter rejects subsequent transcription. The coordinator remains responsible for allocating only one substantial model job across objects/processes and for closing ASR before loading MT.

The default per-call timeout is 180 seconds; the factory permits explicit integer budgets from one to 600 seconds. Failed/timed-out native reports, device or pin mismatches and missing one-file output raise `NativeAdapterError` or a validation error with the evidence directory retained. Actual model/quality validation is a separate allocated action.

## Control verification

Seven persisted tests in `tests/test_native_adapters.py` use real audio-file I/O and mocked native wrappers. They cover exact FLOAT-WAV preservation, prompt/beam forwarding, the inclusive thirty-second bound, invalid audio rejection, checkpoint mismatch before a model call, no silent backend fallback, explicit factory whitelists, unsupported Parakeet behavior, and a concurrent close waiting until its mocked model call returns. Evidence survives close. No actual speech model or accuracy measurement runs in these tests.

```sh
PYTHONPATH=src python -m unittest discover -s tests -p test_native_adapters.py -v
```

This module does not change `inference.py` or the backend used to generate existing detector-training hypotheses. The coordinator must bind a selected native candidate to its validated policy explicitly.
