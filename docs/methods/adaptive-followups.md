# Adaptive follow-ups D32–D34

Declared on 2026-12-01 after observing completed development run `D09-dev-s42-20261201T172224768160+0000` (WavLM linear-probe speaker-weighted macro-F1 0.857752). This evidence motivates testing the WavLM representation with different learning assumptions and learning encoder-fusion weights. These are **adaptive validation-driven follow-ups**, not members of the original thirty-method preregistration and not yet performance claims. They must be committed before their own scored runs. The original D01–D30 IDs remain fixed; supplemental IDs are D31–D34.

## D32: WavLM shrinkage linear discriminant analysis

Input is the existing frozen `wavlm` feature cache; no representation extraction changes. Apply training-fitted standardization and `LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")`. The [official LDA documentation](https://scikit-learn.org/stable/modules/lda_qda.html) explains the shared-covariance generative model and automatic shrinkage. In contrast to D09's discriminative logistic objective, D32 estimates class-conditional means and regularized shared covariance. Shrinkage is relevant when feature width exceeds the number of labeled training clips. Both methods can yield linear boundaries; they differ in statistical fitting assumptions, rather than merely changing C.

LDA uses its empirical training class prior, as supplied by sklearn; it is not silently assigned logistic regression's balanced loss. The comparison must report that difference. Correlated encoder features, small speaker counts and non-Gaussian class distributions can still limit the model. Automatic shrinkage is fitted from training observations only; development/test features cannot tune covariance. D32 retains WavLM's upstream weight-license obligations.

## D33: WavLM nonlinear RBF support-vector classifier

Input is the same frozen `wavlm` cache and a training-fitted standardizer. Use the existing RBF-SVM adapter with C=3, automatic dimension/variance gamma, balanced class weights and deterministic RNG seed. The [official SVM documentation](https://scikit-learn.org/stable/modules/svm.html) describes kernel classifiers. Unlike D09, this candidate can form nonlinear boundaries in representation space. It is not counted as a separate method for each C or gamma trial.

The initial implementation uses `SVC(probability=True)`, including its internal training-data probability fitting. Those internal folds are not speaker-grouped; that is a calibration limitation, not held-out evaluation leakage. Preserve upstream warnings: sklearn 1.9 deprecates that parameter and expects an explicit calibration wrapper in a future migration. Final calibration must still follow the campaign's independent development policy. Neither the internal probability fit nor its completion guarantees calibrated probabilities on new speakers.

## D34: speaker-grouped learned multi-encoder stacking

Input is the existing `multi_encoder` concatenation with its documented XLS-R, WavLM and Whisper block boundaries. Call `fit_context(train_records)` with training speaker IDs matching row order. No geography, source, reference transcript or development observation is used as a feature. Require at least three unique training speakers per class and a consistent class label within each training speaker. Missing support explicitly blocks the method.

The [stacking documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html) motivates training a final estimator on out-of-fold base outputs. This custom implementation enforces speaker groups using [StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html), with three shuffled training-only folds and the run seed. Stratification is approximate with indivisible groups; any training fold missing a class blocks rather than fabricating its predictions.

For each fold, fit a separate standardized balanced logistic classifier for each encoder on that fold's training speakers. Predict its held-out training speakers. Every training row must receive exactly one out-of-fold probability vector from each encoder. Concatenate the three class-probability vectors and fit a balanced logistic meta-classifier (C=1, at most 400 iterations) against the corresponding training labels. Finally refit the three base classifiers on all labeled training rows. Development inference and later frozen-test inference use these refitted bases and the already fitted meta-classifier. They do not optimize fusion weights.

`GroupedStacking` records `fold_metadata_` (support and hashed train/holdout speaker sets), `training_speakers_per_class_`, `oof_assignments_per_row_`, and `stacking_policy_`. Store their audit summary with results/artifacts. These hashes help verify the recorded split recipe; they do not independently adjudicate speaker identity. Generic sklearn group stratification cannot repair mislabeled or duplicated contributor identities.

D27 is the matched equal-probability-average comparator on the same encoder blocks. D34 tests learned fusion against that fixed averaging rule. It requires more training work: nine fold-specific base fits, one meta fit and three full-training base refits. Reuse cached encoder features, apply the normal classifier fit cap, and record failures or timeouts honestly. Learned fusion may still lose to the best individual encoder when training data are small or out-of-fold/base-refit prediction distributions differ.

## Selection and verification

All follow-ups use the same fixed train/development cohort as their comparators. Repeatedly selecting hypotheses from development results creates selection optimism; label that adaptive process and retain the final frozen test as the independent assessment. Do not change the test recipe after seeing test scores or claim a worldwide optimum from this search. A future hyperparameter tuner, if implemented, should use training-only grouped validation and remain tuning within a method rather than inflating the method count.

Four lightweight tests passed before scoring: registry identity/count policy; normalized, ordered LDA/SVM probabilities on synthetic data; explicit rejection of missing/insufficient speaker context; and an instrumented stacking test verifying actual base fitting/prediction rows have disjoint speakers and every row receives one out-of-fold prediction per encoder. These tests validate controls, not Portuguese accuracy. No heavy model job was run while implementing these follow-ups.
