# Measured frontend costs and latency limits

Cached feature extraction time is not the cost of processing new speech. Likewise, a classifier's sub-millisecond `predict_proba` call omits the pretrained encoders that produce its input. The campaign's speed comparison should include frontend inference plus the observed classifier operation, while explicitly labeling what remains unmeasured.

## Evidence selection

`ptdialect.costs` reads saved `.artifacts/features/events.jsonl` events; it performs no encoder run. It requires CPU execution, a ten-second maximum audio condition, positive actual computed rows, positive processed audio duration and positive timed inference. Events flagged synthetic/smoke, cache-hit-only events and samples below 100 computed rows are excluded. Select the largest computed sample per feature, then greater audio duration and latest event line for ties.

The [committed cost table](../../results/infrastructure/feature-costs.json) embeds every selected raw event, source-log hash, line and event digest, as well as model revision, package versions, CPU/dtype, sampling condition and extractor source hash. Classical feature estimates currently use 558 computed clips; speech encoders use 379. These are observed sample-average ratios over their respective audio durations, not controlled single-clip latency measurements or proof that collection conditions were identical beyond the recorded fields.

The estimate is timed frontend computation divided by processed audio seconds. It excludes model loading, audio file reading/decoding/resampling performed outside the timer, cache serialization and the classifier. The timed encoder call includes its own processor/pooling work and its first inference; no separate controlled warmup or CPU-isolation benchmark was recorded. Thread counts, contention and latency percentiles are unreported. Do not infer hardware/compiler details absent from the raw events.

| Frontend | Estimated computation seconds per audio second |
|---|---:|
| MFCC | 0.000714 |
| Combined acoustic descriptors | 0.003317 |
| Wav2Vec2 | 0.036613 |
| HuBERT | 0.039853 |
| WavLM | 0.040979 |
| XLS-R mean/std | 0.105965 |
| Whisper encoder | 0.189993 |
| XLS-R + WavLM + Whisper | 0.336937 |

These are approximate forward-computation RTFs, not total deployment RTFs. The multi-encoder value sums measured serial constituent costs and is about 1.77 times the Whisper-only estimate before classifier work. Shared decoding optimizations, parallel execution, warm deployment and different devices need direct benchmarks rather than invented speedups. Model-load times remain preserved separately as excluded observations; they are not guaranteed cold-start service times.

## API and near-tie selection

`feature_cost(name, table)` returns `known`, `estimated_rtf`, `components`, `provenance` and `reason`. `multi_encoder` sums XLS-R/WavLM/Whisper; `acoustic_xlsr` sums its two measured blocks. Unknown constituents propagate an unknown total. ASR hypothesis features, `acoustic_text` and phone-sequence features remain unknown until actual decoder/recognizer costs are measured. Cached strings are not a justified zero-cost audio frontend. ECAPA or another unmeasured encoder also remains unknown.

For a matched ten-second-condition validation run, add the measured classifier rate `predict_seconds / evaluation_audio_seconds` to the frontend estimate. Verify its model revisions/device/source identity against the cost provenance. Treat the result as an estimated compute-rate tie breaker, with all exclusions above. Do not divide cached wall time by evaluation duration, and do not use a microsecond difference between classifier calls to make a three-encoder frontend appear faster than one encoder.

The campaign's predeclared rule favors faster/simple inference when validation macro-F1 differs by less than 0.005. If the same matched cohort puts D34 and D11 within that band, D34's extra frontends matter despite a possibly tiny faster head call. Unknown-cost methods cannot win a speed tie without a qualifying benchmark. This numerical cost correction does not enlarge the F1 tie band, alter accuracy results or authorize choosing a winner from held-out test performance.

Recreate the evidence from saved raw logs with `python -m ptdialect.costs --events .artifacts/features/events.jsonl --output results/infrastructure/feature-costs.json`. Four lightweight controls verify cache/smoke exclusion, largest-sample selection, additive composite estimates and propagation of unknown costs. See [shared method definitions](README.md) and [per-method input pipelines](registry/README.md).
