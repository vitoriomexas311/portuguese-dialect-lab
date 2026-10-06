# D38 runnable refit, cache preservation and final-recipe controls

D38 implements the fixed four-head vote already declared and measured as a saved-probability diagnostic. It is a supplemental adaptive fusion configuration. Its implementation is not itself a new measured score, does not increase the initial 30 primary methods, and does not erase the negative regional diagnostic. An observed national validation maximum is not independent evidence of superiority.

## Layout and fitting

`extended_features.build_features` is a **new outer** route. For `multi_encoder_qwen` it requests existing `multi_encoder` 5,120 values and `qwen_encoder` 2,048, requires exact record-ID/row/width alignment, and concatenates them. Established names forward to the frozen dispatcher. `features.py`, `feature_dispatch.py`, `mlx_features.py` and `mlx_runtime.py` remain byte-unchanged, preserving original component cache identities. Component events stay in the existing root event stream. No new composite vector copy is permanently cached.

`FourEncoderFusion` splits widths `(2048,1536,1536,2048)` and trains four independent scaler/logistic adapters, each C=1, `class_weight='balanced'`, `max_iter=400` and the run seed. Scaling sees labeled training rows only. All declared classes must occur in training; class columns are aligned before the fixed quarter-weight probability mean. Training context fields and unlabeled pool rows do not fit these heads. A scalar C argument is rejected before feature extraction in the runner and by the estimator API.

The composite uses the original XLS-R/WavLM/Whisper-small IDs and the audited official Qwen 0.6B pin. A D11 medium/large scoped substitution cannot enter this layout. The established canonical audio preparation and original per-clip evidence budget are unchanged. Whole 1–10 s durations are supported; the final campaign can use 3 and 10 s. A 30 s request is an explicit blocked-data condition, not a silently recapped measurement.

## Artifacts, inference and costs

Result/artifact `feature_routing` records ordered component IDs/widths and exact outer-router/estimator source hashes. All four original component identities remain saved, including model pins, preprocessing/package/source identity and isolated Qwen runtime provenance. Frozen selection records that routing recipe and every model revision; test execution rejects a different routing/estimator source or scalar parameter recipe. Changing a wrapper after freeze therefore cannot quietly change the classifier definition.

Inference requires explicit immutable pins for **all four models**, including Qwen's audited revision even if generic unpinned operation is requested. It obtains metadata without loading speech models, verifies current routing/estimator hashes, and requires all four full component identities to equal training provenance. It reports CPU and isolated Metal components separately. Missing/ambiguous identities, incompatible runtime/source, wrong widths or unsupported backbones fail before applying the head. Existing input-label scope warnings and empirical abstention behavior remain in force.

Each substantial encoder is disposed before the next loads; the MLX subprocess exits before classifier prediction and subsequent ASR. Most initial 10 s screening rows already exist in identity-matched caches, but a new 3 s condition can require real extraction and therefore still needs allocation. There is no encoder run authorized merely by adding D38 code.

`costs.feature_cost` now recognizes the four-part composite, but knownness requires every component's qualified exact-identity timing. A CPU-only table without a compatible Qwen measurement leaves D38 cost unknown; it never inherits triple-encoder cost or a tiny cached head time. Current measured Metal frontend RTF is separate device evidence, not an automatic CPU-comparison qualification.

## Actual refit verification after allocation

From integrated main, run the ordinary screening recipe:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python \
  -m ptdialect.cli experiment .artifacts/data/benchmark.jsonl D38 \
  --seed 42 --train-limit 150 --eval-limit 50 --labeled-fraction 0.8 \
  --duration 10 --split dev
```

Set `D38_RUN_JSON` to the actual completed run JSON returned by that command, then verify saved probabilities:

```sh
PYTHONPATH=src .venv/bin/python -m ptdialect.verify_four_encoder \
  --run "$D38_RUN_JSON" \
  --diagnostic results/fusion/69d2da1b7ff37c89-fixed-four-encoder/analysis.json \
  --output results/fusion/d38-national-refit-verification.json
```

The verifier requires exactly matched dev cohort fields and anonymous clip/group/reference pairing. It checks maximum absolute probability difference <=1e-5, zero argmax mismatches and matching recorded macro-F1, storing both source hashes and actual differences. Equal scalar F1 alone is insufficient: synthetic controls confirm changed probabilities with unchanged decisions fail. No model/audio or sealed-test input is loaded by verification. A mismatch is durable evidence requiring investigation and a committed fix before rerunning; it is not automatically averaged away.

A separately allocated regional reproduction uses `benchmark-regional.jsonl --allow-exploratory` with the same screening arguments and compares against `results/fusion/37866920d3e65e11-fixed-four-encoder/analysis.json`. It verifies the negative diagnostic rather than selecting a better weight. No new ratio is searched. Final test/refit is reserved for a committed selection after genuine screening reproduction; this document does not claim that phase is completed.
