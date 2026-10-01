# Estimator contract verification

Verified locally on 2026-12-01 using the campaign Python environment. This is synthetic interface verification, **not dialect accuracy evidence**, and must not enter a benchmark leaderboard or completed scored-experiment count.

Two smoke invocations exercised every D01–D30 implementation. D01–D24 and D28–D30 used 36 artificial examples across three integer classes, explicit two-source context, and a two-parent/three-child synthetic hierarchy. Neural heads were limited to one epoch. Feature dimensions followed the registry: 8,192 for log-mel, 4,096 for layer pooling, and 32,768 for temporal bins. D28/D30 received six artificial unlabeled examples; D29 received paired input features offset by 0.01. Text/phone models received artificial token sequences, not speech-derived evidence.

D25/D26 used 30 artificial acoustic/text examples in the 175-column object-array contract. D27 used 30 artificial examples with the feature module's declared `(2048, 1536, 1536)` block widths. All three fusion estimators also passed pickle round-trip prediction equality.

Observed assertions for all thirty configurations:

- `fit` returned without an implementation error.
- `predict_proba` returned the expected `(4, 3)` array.
- Every probability was finite and every row summed to one within 1e-5.
- Registry contained exactly thirty IDs.

The SVM smoke emitted an upstream scikit-learn 1.9 deprecation warning for `SVC(probability=True)`; it remained functional. The project supports scikit-learn below version 2, so this needs migration to explicit calibration before scikit-learn 1.11 removes the parameter. Preserve the warning rather than hiding it in research logs.

The campaign coordinator owns maintained regression tests and real-data validation. A synthetic pass does not verify data provenance, speech encoders, model quality, statistical convergence, generalization, active-learning gains, calibration or translation accuracy.
