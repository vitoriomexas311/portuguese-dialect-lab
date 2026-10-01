# Local feature runtime evidence

These runs test infrastructure and throughput on ten VoxForge recordings (five per national self-report variety, ten distinct contributor IDs). **They measure no dialect-classification accuracy and establish no worldwide coverage.** The frozen local manifest digest is recorded without redistributing audio or transcripts.

| Uncached feature run | Audio | Encoder inference | RTF | Load | Whole-process peak RSS |
|---|---:|---:|---:|---:|---:|
| Wav2Vec2 CPU, 10 clips | 42.812 s | 2.681 s | 0.0626 | 4.075 s | 1.166 GB |
| XLS-R-300M CPU, 10 clips | 42.812 s | 4.832 s | 0.1129 | 3.269 s | 2.252 GB |
| XLS-R-300M MPS attempt | unavailable | unavailable | unavailable | unavailable | unavailable |

CPU encoder timings include first-call initialization; model loading is separate and the weights had already been downloaded by earlier infrastructure actions. These short clips average 4.28 seconds. Neither timings nor memory can be assumed to scale linearly to ten-second clips. Peak RSS is the entire Python process, not isolated model weights. The module source hash in each feature event records the extractor loaded by that process; subsequent source commits intentionally invalidate old caches.

The MPS process aborted with native Objective-C exception `MPSNDArray arrayViewWithShape:strides` and exit 134 on macOS 14.8.4 / torch 2.15.0. Python could not write its planned report, so the failure JSON explicitly distinguishes observed error/exit evidence from unavailable timings and commit metadata. No MPS quality or throughput comparison was completed. Use CPU for this environment until a separate compatibility repair is validated.

## Initial serial extraction schedule

For a 30-minute audio subset, straight-line CPU inference-only extrapolation gives approximately 113 seconds for Wav2Vec2 and 203 seconds for XLS-R. These are planning estimates, not measured 30-minute results. Allow a factor of three for longer clips, I/O, startup and variance, plus separate download time. Reserve an initial 30-minute extraction slot and reassess after each backbone.

1. Extract XLS-R-300M mean/statistics, layer means and temporal bins for the shared frozen subset; all heads reuse these caches.
2. Extract Wav2Vec2, then HuBERT and WavLM sequentially. WavLM is separately marked CC-BY-SA-3.0 from its linked weight license, not assumed MIT from code.
3. Benchmark Whisper encoder on ten clips before scaling: its fixed thirty-second input padding makes short-clip extrapolation different.
4. Run ECAPA only after the optional dependency/runtime is verified; it is outside the current 30-method registry and must not replace a blocked preregistered method.
5. Keep a single substantial model job active; release each encoder before the next. Run head fitting against cached features rather than reloading encoders per trial.

Genuine phone recognition and ASR-hypothesis generation are additional model jobs; they are not free side effects of feature extraction. Stage them against the remaining time budget and retain failure statuses instead of substituting reference transcripts.
