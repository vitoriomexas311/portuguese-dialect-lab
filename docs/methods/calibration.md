# Development-only calibration and abstention

Calibration changes the interpretation of class confidence. It does not establish that an audio sample belongs to a known Portuguese variety, and a low held-out classification error does not guarantee calibrated probabilities on a new corpus.

## API and fitting objective

```python
from ptdialect.calibration import (
    fit_temperature, apply_temperature, choose_abstention_threshold,
)

temperature = fit_temperature(prob_calibration_dev, y_calibration_dev, calibration_speakers)
prob_threshold_dev = apply_temperature(prob_threshold_dev, temperature["T"])
selective = choose_abstention_threshold(
    prob_threshold_dev, y_threshold_dev, threshold_speakers,
    target_accuracy=.90, min_speakers=5, min_coverage=0.0,
)
# Freeze T, threshold and their development-partition identities before test.
prob_test_calibrated = apply_temperature(prob_test, temperature["T"])
accepted = prob_test_calibrated.max(axis=1) >= selective["threshold"]
```

`fit_temperature(prob_dev, y_dev, speaker_ids)` returns JSON-serializable metadata including `T`, `fit_method`, `nll_before`, `nll_after`, optimizer status, support, bounds and weighting. Every clip has weight `1 / number_of_calibration_clips_from_that_speaker`, so every speaker contributes the same total fitting weight.

Let `a = log(T)`. The fitted scalar minimizes weighted mean negative log likelihood plus `0.001 * a²` on `a ∈ [-3, 3]`, using bounded SciPy scalar optimization. The weak penalty favors identity scaling when evidence for a change is small. If the optimizer fails or its penalized objective does not improve on T=1, retain T=1 and record that choice. The fitted T range is approximately 0.050–20.086.

`apply_temperature(prob, T)` calculates `softmax(log(prob) / T)`, using stable row-centered logarithms. This is equivalent to scalar temperature scaling of the unavailable original classifier logits, up to a row additive constant. Exact zero input support remains zero. Negative-log-likelihood diagnostics floor reference probabilities at `1e-15`; metadata reports exact-zero reference cases because temperature cannot restore a class assigned zero probability.

Inputs must be nonempty, finite normalized probability matrices with at least two class columns, matching integer labels, and matching nonempty speaker identities. T must be a finite positive scalar. Functions reject malformed inputs rather than silently normalizing invalid probability rows. With ordinary floating-point ranges, positive scalar temperature preserves row argmax and therefore closed-set F1. Fit calibration after classifier selection; do not use it to claim that the classifier itself improved.

## Partition isolation and selection

Models train exclusively on training data. Fit T on independent development speakers. Prefer a separate development speaker subset for selecting the abstention threshold, and reserve another development subset for method ranking where data permits. Store the exact speaker/record digests and split recipe. If data cannot support these distinct development roles, report reuse and its optimistic selection bias explicitly; never move test examples into development to create support.

The numerical functions cannot recognize a test array. The coordinator must enforce split provenance, freeze the model/T/threshold recipe before inspecting final test results, and apply the frozen transforms without refitting. When comparing methods, use the same development partition roles across them. No test label may influence classifier selection, temperature, confidence threshold, annotation acquisition or stopping.

## Empirical threshold selection

`choose_abstention_threshold(prob_dev, y_dev, speaker_ids, target_accuracy=.90, min_speakers=5, min_coverage=0.0)` searches unique confidence values in ascending order. It accepts clips with maximum calibrated probability at least the candidate threshold, retaining confidence ties together. It returns the feasible threshold with the greatest weighted development coverage.

A feasible set must meet the empirical accuracy target, include at least five independent speakers (or a larger requested minimum), and meet optional minimum coverage. Weighted coverage is accepted original full-development speaker weight divided by total full-development speaker weight. Empirical accepted accuracy restricts those same original clip weights to accepted rows and renormalizes their total. It does not give a speaker's one accepted clip the same mass as every clip accepted from another speaker.

If no candidate meets all constraints, metadata reports `feasible=False`, `threshold=1.01`, zero coverage/support, and `empirical_accuracy=None`. This abstains on every valid probability row. Do not replace the missing accuracy with 1.0 or claim that an unsupported threshold met the target. The five-speaker rule is a minimum support guard; it supplies no confidence guarantee and can still yield a noisy estimate. The accuracy target is global, not a guarantee for each dialect.

Final reporting should show frozen-threshold test coverage, accepted accuracy with uncertainty, and an overall score that counts abstentions as errors. Keep closed-set F1 separate. Accepting no examples has zero coverage and undefined accepted accuracy; it cannot be called a high-accuracy recognizer.

Before the first canonical test, runner artifacts and public evidence also
record `calibration_identity`: ordered development-clip digest, ordered
contributor digest, sorted unique-contributor digest, row/group counts and
benchmark identity. The order is the complete eligible DEV slice of the
canonical manifest, rather than the capped ASR development sample. An
augmented TRAIN-only manifest preserves that DEV order and content. This binds
the stored temperature/threshold to its actual development population without
publishing raw identifiers; test labels never define these digests.

## Evidence and verification

[Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017](https://proceedings.mlr.press/v70/guo17a.html) studies temperature scaling as a post-processing calibration method. This campaign adds speaker weighting, bounded log-temperature optimization and a small identity penalty. Those are explicit research design choices, not a claim to reproduce all experimental settings or guarantees from that paper. New sources and unseen varieties can invalidate empirical development calibration.

Nine lightweight control tests in `tests/test_calibration.py` passed on 2026-12-01. They check T=1 identity, zero support, normalized rows and argmax order; softening overconfident predictions; sharpening underconfident correct predictions; equal-speaker weighting under duplicate clips; malformed inputs; maximal feasible threshold coverage with ties; insufficient independent speakers; minimum coverage constraints; and invalid selection settings. Their synthetic data tests numerical controls only and does not count as Portuguese detector evidence.

Run the controls with `python -m unittest discover -s tests -p 'test_calibration.py' -v` from an installed project environment, or prefix `PYTHONPATH=src` in a source checkout.
