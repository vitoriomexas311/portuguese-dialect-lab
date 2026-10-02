# Training-only grouped C selection

Four allocated cache-only jobs completed on 2026-12-01. Their recorded training digest is identical (`b934b36c4bee6deb5f65c861c2cf949e14d0386c685084984268b0f140a3d564`), with 236 labeled training clips. All three fold definitions, hashed speaker groups and training/validation row digests match across the jobs. No outer development/test feature or annotation selected these parameters.

| Method | Selected C | Mean inner-fold macro-F1 | Minimum–maximum fold score | Evidence |
|---|---:|---:|---:|---|
| D11 Whisper linear probe | 1 | 0.909031 | 0.869166–0.975275 | [D11-s42.json](D11-s42.json) |
| D09 WavLM linear probe | 0.01 | 0.734399 | 0.673248–0.833873 | [D09-s42.json](D09-s42.json) |
| D02 MFCC RBF-SVM | 10 | 0.520306 | 0.427935–0.646910 | [D02-s42.json](D02-s42.json) |
| D33 WavLM RBF-SVM | 1 | 0.699652 | 0.609531–0.749443 | [D33-s42.json](D33-s42.json) |

Every candidate uses the same three speaker-grouped training folds and fits its scaler within each training fold. The fixed grid is 0.001, 0.01, 0.1, 1 and 10. Selection maximizes arithmetic mean speaker-balanced macro-F1, with exact ties favoring lower C. Full candidate scores and fold support remain in the JSON files. The displayed range is not a confidence interval over a new population.

D11 selected its existing default C=1, so this result does not justify a new identical detector run or an increased method count. D09 changes from default 1 to 0.01; D02 changes from default 3 to 10; D33 changes from default 3 to 1. The SVM defaults of 3 were not separate candidates in this predeclared five-point grid. These are parameter choices within their existing method IDs.

The first three jobs recorded integrated commit `c73f40594f915992d9111777f5306e586d0ed8f7`; D33 recorded `54015fb092e1e777550615e02450e98b75e5524e`. Cache preflight verified every required Whisper/WavLM/MFCC object. The loader never constructs an encoder or fills misses, and no new feature extraction ran. SVM emitted the already documented upstream `probability=True` deprecation warnings; no warning was hidden or treated as a calibration guarantee.

These selected maxima are inner-CV selection evidence, not independent quality estimates or outer development results. They cannot establish worldwide Portuguese dialect accuracy, prove a tuned variant improves over its default, or select a final system using test data. The coordinator must record any parameter override in a subsequent matched development comparison and freeze the chosen recipe before final testing. See [tuning design and limitations](../../docs/methods/tuning.md).
