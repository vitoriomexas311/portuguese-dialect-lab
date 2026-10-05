# D36 speaker-balanced fusion: adaptive development result

D36 did not improve five-region development macro-F1 in this run: **0.5027**, compared with D27's **0.5148** (difference −0.0121, or −1.21 percentage points). This is a single adaptive comparison on the same small exploratory development cohort. It establishes neither statistical significance nor behavior on unseen corpora or the thirty-target inventory. The attempted national run failed because current-implementation feature caches were incomplete; its guard prevented encoder inference. National D36 quality remains unmeasured.

| Five-region development | D27 | D36 |
|---|---:|---:|
| Speaker-balanced macro-F1 | 0.5148 | 0.5027 |
| Speaker-balanced balanced accuracy | 0.5178 | 0.5067 |
| Labeled training clips / contributor groups | 327 / 29 | 327 / 29 |
| Held-out development clips / groups | 142 / 13 | 142 / 13 |

The comparison check verifies identical benchmark identity, training/evaluation row digests, labels, seed 42, ten-second condition, 0.8 grouped labeled fraction, counts and complete frozen feature identities. The unlabeled pool contains 89 clips, unused by either head. The audited feature implementation hash is `15b0d3e909af135d144960b0c6c468312785bd758d28846baae04fae2d1ec9ae`. Frozen checkpoint revisions and package versions are recorded in both original run JSONs. D36 changes both weighted scaling and weighted loss, with fixed equal fusion; it does not isolate either change separately.

D36 gives each of the five classes weight 65.4 (relative mass 0.2). Training contributor-group counts in sorted label order are 5, 6, 7, 8, 3; observed weights range from 0.40875 to 10.9. Groups remain corpus accounts, not verified people. The upweighting of small groups and the limited support make this a plausible objective to test, not an assurance of improved estimation. Small read-speech samples, prompt/recording confounds and overlapping source cohorts remain; see [regional controls](../../results/controls-regional/README.md) and [coverage](../../results/coverage/README.md).

Both attempts executed integrated source `500d2e1779717b552a6a4cdd6569703a0fc9cdc1`. The fine-region attempt completed in 1.13 seconds total, with 0.162 seconds classifier fitting. The national attempt failed after 0.182 seconds before fitting. The earlier national D27 run used implementation hash `00c2d90a…`; no old-identity cache was relabeled or copied into the current identity. Existing benchmark files, contributor splits, feature source and sealed test quality/audio were untouched. Development references were not features.

The execution wrapper patches both `_FrozenEncoder` construction and `_audio` waveform loading to raise immediately. Its recorded SHA-256 is `9315d95895e5535d9090d066db8d3b858dac8b026dbbcf970ab74c2841dda406`. This guard is an execution constraint, not a different estimator. To reproduce from the main checkout after code integration, with pre-existing caches:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=src \
.venv/bin/python scripts/run_d36_cache_only.py
```

No cache miss is allowed to trigger audio/model work. The code file is the exact local wrapper used; both attempted runs use 150/50 per-label caps and development only. No neural job, extra data download, feature-cache rewrite or fallback was performed.

Evidence: [aggregate comparability audit](../../results/tuning/d36-speaker-balanced.json), [completed regional run](../../results/experiments/D36/D36-dev-s42-20261201T192158589547+0000.json), [failed national attempt](../../results/experiments/D36/D36-dev-s42-20261201T192159749820+0000.json), [declared D36 recipe](registry/D36.md), and [D27 comparator](../../results/experiments/D27/D27-dev-s42-20261201T182806859006+0000.json).
