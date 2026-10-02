# Training-only regularization tuning

Tuning C changes a recorded configuration parameter; it does **not** create an additional independent detector method. This module supports D11/Whisper, D09/WavLM, D02/MFCC-RBF-SVM and D33/WavLM-RBF-SVM. Their registered feature must match any supplied `--feature` argument. Other detector architectures are rejected rather than silently treated as logistic regression.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
python -m ptdialect.tuning --manifest .artifacts/data/benchmark.jsonl \
  --method D11 --feature whisper --output results/tuning
```

`--output` may name a JSON file or a destination directory. Run from integrated, committed code only after the coordinator allocates the inexpensive cached job. The module writes a running checkpoint, then a completed/blocked/failed result containing the source-code commit, manifest identity, training digest, feature identity and exact candidate/fold evidence. It does not refit or score a selected model on outer development/test data; that is a subsequent explicitly recorded experiment.

## Cohort and inner folds

Only manifest rows whose split is `train` supply labels or features. Label names are observed from that training subset. Structural speaker/session/hash validation can inspect manifest identity metadata, but outer development/test annotations never select C. Use `balanced_subset` at 150 clips per training label with seed 42, then the current runner's `labeled_pool_split(fraction=.8, seed=42)`. The retained unlabeled pool is excluded from tuning. Compare recorded training digests to the intended screening run: a historical clip-based split and a later speaker-grouped split are not automatically the same cohort.

Require at least three independent labeled training speakers per class and a consistent label within every supplied speaker. `StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)` creates common folds for all candidates. Both the training and validation side of every fold must contain every class. Missing support or a group overlap blocks the run. Whole speaker groups remain isolated even when their clip counts differ.

The fixed C grid is `0.001, 0.01, 0.1, 1, 10`. Every candidate/fold constructs a fresh estimator, so its standardizer fits that fold's training rows only. Score held-out fold predictions with speaker-balanced macro-F1. Select the highest arithmetic mean across three folds; exact mean-score ties prefer smaller C, meaning stronger regularization. Log all three scores, their mean/min/max, timings, speaker counts and hashed training/validation sets. These ranges summarize the three fitted folds, not a population confidence interval. The overall classifier-tuning block has a five-minute cap; partial candidates cannot silently become a completed selection.

## Cache-only behavior

The loader never calls `build_features` or instantiates a speech encoder. It resolves the current extractor/model identity, computes the same content/config cache keys, and reads existing `.npz` objects plus matching JSON sidecars. It validates width, finiteness, identity and row order. Any missing/unverified object produces `blocked_dependency`; no cache miss triggers new extraction. Identity resolution may perform a model-metadata lookup, but does not download or load model weights. Immutable cache hits need no model lock. The loader intentionally depends on the existing extractor's private identity/key helpers; future extractor changes require reviewing this cache contract.

`EstimatorAdapter(..., C=None)` preserves previous defaults: logistic C=1, SVM C=3. `set_params(C=value)` and sklearn cloning support explicit positive scalar overrides. C overrides on forest/boosting/LDA adapters are rejected. Candidate scaling stays inside estimator fitting; no globally fitted tuning scaler is reused across folds.

## Interpretation and verification

The [official grouped stratification documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html) motivates respecting speaker identity; [model-selection guidance](https://scikit-learn.org/stable/modules/cross_validation.html) describes keeping selection separate from final evaluation. Grouping does not resolve mislabeled contributors, source/style confounds or unobserved real-person overlap. SVC's internal probability-fitting folds remain clip-based; that limitation and later independent calibration still apply.

The result's `parameter_overrides` is intended for the runner's explicit recorded override path. Freeze the selected parameter and data recipe before test access. A favorable training-group CV score makes no claim about global development accuracy, regional dialect coverage or a universal best model. Record adaptive selection history alongside the [follow-up declaration](adaptive-followups.md).

Five lightweight controls passed before real tuning: default C preservation and clone/set-params behavior; fold-local scaler fits with speaker disjointness; exact-score tie handling; insufficient-group rejection; and a cache miss/hit test proving the encoder constructor is never called. These synthetic checks are numerical/isolation verification, not Portuguese performance evidence.
