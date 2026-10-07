# D38 actual refits: preserve the mismatch and separate factory correctness

Actual national D38 scored **0.980483** macro-F1 on the original 79 development clips / 18 supplied groups. It reproduced every diagnostic class decision and scalar F1, but its first strict probability check **failed**: maximum difference 0.006325103, above the prespecified 1e-5 tolerance. That failed JSON is preserved unchanged. Equal F1 is not relabeled as probability equivalence.

The actual regional refit scored **0.469171**, below original D27's 0.514838. Its probability check passed: maximum difference 5.9605e-8, zero argmax mismatches and identical F1. It was explicitly cache-only: `_FrozenEncoder`, `_audio` and MLX worker execution were patched to raise, and all forbidden-call counters remained empty. No encoder or audio loading occurred in that regional run.

![Saved numerical correctness checks](comparison.png)

[SVG](comparison.svg) · [Complete cached-input/head/replay audit](../d38-input-and-legacy-replay-audit.json)

The left panel compares raw saved vectors; exact zeros are annotated at the logarithmic plot floor, not estimated as nonzero drift. The right panel compares numerical reproduction checks, not independent quality scores across tasks. The 1e-5 threshold was never relaxed.

## What differs in the national inputs

The original national D27 features used extractor source SHA `00c2d90…`; the frozen current extractor is `15b0d3…`. A read-only Git diff of original code commit `767a4ff49663883297b1b85488c6150c3b363e63` against the refit source shows only addition of explicit `MODEL_REVISIONS` override support. Audio preparation and encoder arithmetic are unchanged. The namespace change legitimately required missing current-identity CPU vectors to be recomputed; no old cache was rewritten or silently aliased.

All four model IDs/revisions, saved package versions, seed 42, C=1, class weights and sample counts agree. The actual fitted heads each saw 236 labeled training clips. The validation units and training/evaluation digests match exactly.

| Component | Max raw training-vector difference | Max raw dev-vector difference | Changed training rows | Max same-current-input head probability difference | Legacy / current optimizer iterations |
|---|---:|---:|---:|---:|---|
| XLS-R | 6.1989e-6 | 0 | 73 / 236 | 0.025156 | 48 / 51 |
| WavLM | 5.1856e-6 | 8.1658e-6 | 194 / 236 | 0.000454 | 36 / 36 |
| Whisper | 0 | 0 | 0 / 236 | 0 | 24 / 24 |
| Qwen | 0 | 0 | 0 / 236 | 0 | 21 / 21 |

XLS-R's dev tensors are identical, while its training tensors differ slightly. Its scaler mean changes by at most 5.44e-7 and scale by 2.60e-7; fitted coefficients change by 0.001906 and intercept by 0.020966. On the **same** current dev inputs, the old/new XLS-R head probabilities differ by up to 0.025156 before quarter-weight averaging. WavLM's direct dev-input perturbation changes the old head output by at most 6.62e-6; its changed fitted head contributes the larger 0.000454 drift. Whisper and Qwen cached tensors, scalers, coefficients and intercepts match exactly.

Thus observed training-input differences and optimization sensitivity account for a changed numerical result; this is not evidence of a different mixing ratio, label pairing or checkpoint. **The low-level cause of input generation variation remains unproved.** Historical CPU thread counts were absent from cache identity, and no controlled encoder thread/kernel/processor probe was run. Threading, backend or format hypotheses are not promoted to established causes.

## Identical-tensor control establishes the implementation equation

The coordinator separately authorized a cheap train-only head replay using the **exact legacy CPU cached tensors**, the same unchanged Qwen cached tensors and labels. It ran the real `FourEncoderFusion` class without any speech encoder or audio reads. Its output differs from the prior saved fixed vote by at most **4.4703e-8**, with zero argmax mismatches, comfortably within 1e-5.

This isolates the factory equation from regenerated-input drift: when inputs are identical, the implementation reproduces the prior vote. It is a correctness control, not independent validation, a new method score or a replacement for the failed current-input verification. Small remaining 1e-8 differences are consistent with the original three-head float32 averaging versus four-head float64 accumulation; no threshold change is required.

The regional identical-cache case independently reproduces the diagnostic within 5.9605e-8. These controls support the fixed equal-vote implementation. The actual national 0.980483 remains a measured adaptive validation point under the current input realization, subject to the existing small-group/source-confound and held-out evaluation limits. Nothing here establishes accuracy for unseen Portuguese varieties or formal superiority.

## Durable actual evidence and resource use

| Actual run/control | Result | Resource scope |
|---|---|---|
| [National D38](../../experiments/D38/D38-dev-s42-20261201T202055302422+0000.json) | F1 0.980483; [strict current-input mismatch](../../fusion/d38-national-refit-verification.json) preserved | Experiment 489.55 s; external guard 491.73 s; peak descendant RSS 2.481 GiB; cap 1800 s / 10 GiB |
| [National identical-input audit](../d38-input-and-legacy-replay-audit.json) | Max probability difference 4.4703e-8 | Cached tensor reads plus four train-only CPU linear heads; no audio/encoder |
| [Regional D38](../../experiments/D38/D38-dev-s42-20261201T203615454056+0000.json) | F1 0.469171; [strict verification passed](../../fusion/d38-regional-refit-verification.json) | Experiment 1.19 s; external guard 3.07 s; peak RSS 0.410 GiB; [zero forbidden calls](../d38-regional-cache-only.json) |

[National guard/command](../d38-national-guard.json) and [regional guard/command](../d38-regional-guard.json) retain exact invocations and limits. The original failure preceded the audit; no model, weight, tolerance or source fix was inserted to erase it. Frozen feature/dispatcher/MLX worker/outer-router/estimator sources stayed unchanged throughout these actual runs.

To reproduce the saved-input audit after its source commit is integrated:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python \
  -m ptdialect.audit_four_encoder_inputs \
  --manifest .artifacts/data/benchmark.jsonl \
  --d27-path results/experiments/D27/D27-dev-s42-20261201T174247145689+0000.json \
  --d37-path results/experiments/D37/D37-dev-s42-20261201T195124001838+0000.json \
  --d38-path results/experiments/D38/D38-dev-s42-20261201T202055302422+0000.json \
  --cache .artifacts/features \
  --output results/infrastructure/d38-input-and-legacy-replay-audit.json
```

It requires trusted local fitted artifacts and every exact source cache. A missing vector fails with no extraction fallback. Only train/dev metadata and arrays are used; no sealed-test audio or predictions are accessed. The published audit records its committed analysis source hash, source run hashes, cache-key digests and all per-head comparisons.
