# Training-distance novelty: mixed improvements, persistent rejection gaps

Two fixed train-distance scores did **not** provide consistent unseen-label rejection. Mahalanobis false acceptance remained **85–100%** across the ten folds. Cosine neighbors helped some folds, most clearly D27 with Interior SP withheld (unknown acceptance **95.0% → 37.5%**), but worsened D27 with Paulistano withheld (**65.0% → 95.0%**). These are related development diagnostics with only two or three unknown contributor accounts per fold, not evidence of worldwide coverage or a deployable unknown detector. No primary detector ID was added.

![Distance and confidence novelty comparisons](train-distance-novelty.png)

The Interior SP cosine example uses exactly the same fixed D27 predictions. AUROC rose from 0.335 to 0.817 (cosine 95% conditional interval 0.610–0.995); the paired AUROC difference interval is +0.129 to +0.854. Unknown false acceptance changed by −57.5 percentage points, with a paired interval of −100 to −15 points. **Only two unknown accounts** support this result. Known coverage changed from 90.6% to 92.8%, while known accuracy counting rejected examples wrong decreased from 45.4% to 43.2%. The example is an adaptive observation for future independent validation, not a significance claim after multiple comparisons or a selected production recipe. All folds, including negative ones, appear below.

Each selector independently targets at least 90% known development contributor weight. Actual coverage ranges from **90.03% to 98.64%**, because ties and coarse per-contributor clip weights can jump over the target. These are **not identical achieved-coverage operating points**. The same known development examples choose thresholds and report metrics; unknown labels never choose a threshold. Known coverage reuse is optimistic, and raw distance thresholds are not calibrated probabilities. Accepted-only accuracy and all percentile/paired intervals are separate JSON fields.

## D11: all fixed selectors

| Withheld label | Selector | AUROC | Unknown accepted | Known coverage | Known accuracy, rejects wrong |
|---|---|---:|---:|---:|---:|
| Interior SP (n=2) | Confidence baseline | 0.684 | 92.5% | 90.4% | 37.2% |
| Interior SP (n=2) | Within-class Mahalanobis | 0.660 | 95.0% | 90.6% | 34.1% |
| Interior SP (n=2) | 5 cosine neighbors | 0.558 | 92.5% | 90.2% | 34.2% |
| Mineiro (n=3) | Confidence baseline | 0.520 | 91.3% | 90.5% | 48.7% |
| Mineiro (n=3) | Within-class Mahalanobis | 0.370 | 96.7% | 92.8% | 49.3% |
| Mineiro (n=3) | 5 cosine neighbors | 0.480 | 89.6% | 90.5% | 44.3% |
| Nordestino (n=3) | Confidence baseline | 0.524 | 90.0% | 90.3% | 42.6% |
| Nordestino (n=3) | Within-class Mahalanobis | 0.481 | 85.6% | 97.0% | 45.8% |
| Nordestino (n=3) | 5 cosine neighbors | 0.475 | 85.6% | 90.1% | 42.6% |
| Carioca (n=3) | Confidence baseline | 0.403 | 93.3% | 93.5% | 48.4% |
| Carioca (n=3) | Within-class Mahalanobis | 0.431 | 98.3% | 90.3% | 45.5% |
| Carioca (n=3) | 5 cosine neighbors | 0.424 | 76.1% | 93.4% | 46.8% |
| Paulistano (n=2) | Confidence baseline | 0.605 | 97.5% | 91.8% | 43.6% |
| Paulistano (n=2) | Within-class Mahalanobis | 0.514 | 85.0% | 90.1% | 45.0% |
| Paulistano (n=2) | 5 cosine neighbors | 0.431 | 87.5% | 90.0% | 47.5% |

## D27: all fixed selectors

| Withheld label | Selector | AUROC | Unknown accepted | Known coverage | Known accuracy, rejects wrong |
|---|---|---:|---:|---:|---:|
| Interior SP (n=2) | Confidence baseline | 0.335 | 95.0% | 90.6% | 45.4% |
| Interior SP (n=2) | Within-class Mahalanobis | 0.622 | 100.0% | 90.6% | 47.2% |
| Interior SP (n=2) | 5 cosine neighbors | 0.817 | 37.5% | 92.8% | 43.2% |
| Mineiro (n=3) | Confidence baseline | 0.417 | 96.5% | 90.5% | 53.2% |
| Mineiro (n=3) | Within-class Mahalanobis | 0.388 | 98.3% | 93.5% | 54.7% |
| Mineiro (n=3) | 5 cosine neighbors | 0.470 | 98.2% | 95.7% | 55.7% |
| Nordestino (n=3) | Confidence baseline | 0.606 | 82.2% | 90.3% | 49.0% |
| Nordestino (n=3) | Within-class Mahalanobis | 0.300 | 100.0% | 97.0% | 54.3% |
| Nordestino (n=3) | 5 cosine neighbors | 0.475 | 96.7% | 96.0% | 51.7% |
| Carioca (n=3) | Confidence baseline | 0.406 | 97.8% | 90.4% | 55.9% |
| Carioca (n=3) | Within-class Mahalanobis | 0.471 | 96.7% | 96.0% | 58.4% |
| Carioca (n=3) | 5 cosine neighbors | 0.341 | 98.3% | 91.6% | 57.4% |
| Paulistano (n=2) | Confidence baseline | 0.749 | 65.0% | 90.9% | 41.7% |
| Paulistano (n=2) | Within-class Mahalanobis | 0.698 | 87.5% | 98.6% | 45.3% |
| Paulistano (n=2) | 5 cosine neighbors | 0.502 | 95.0% | 94.7% | 45.2% |

## What was fitted and held fixed

For each removed class and representation, the remaining training rows alone fit an unweighted StandardScaler and unwhitened 32-dimensional randomized PCA, seed 42, QR-normalized power iteration with seven iterations and ten oversamples. All ten fits used 32 components; their training sizes were 243–285 rows. Mahalanobis scores use known-class training centroids and a shared LedoitWolf covariance of within-class residuals (`assume_centered=True`). All covariance matrices had rank 32, finite positive eigenvalues and shrinkage 0.0480–0.0888. The other score averages cosine distance to five L2-normalized projected training vectors; several clips from one account can occupy several neighbor slots. No development vector entered the scaler, PCA, covariance, centroids or neighbor reference bank.

D11 uses the original 1,536-dimensional Whisper-small features. D27 distance scoring uses concatenated 5,120-dimensional XLS-R/WavLM/Whisper features; its **unchanged classifier predictions** remain the original equal-average three-head fusion. The two distances share one projection within each fold/representation. No classifier, probability calibration or unknown class was refitted. The original head probabilities were replayed from the hash-pinned prior CSV, with exact row/group/class ordering checks. Before reporting a fold, the confidence baseline reproduced every original metric and every original 1,000-draw bootstrap interval to 1e-12.

The bootstrap uses the same 1,000 complete-contributor draws for all three selectors in a fold, stratified by the original five reference labels. Paired intervals are new-minus-confidence differences on those shared draws; positive AUROC and negative false-accept differences favor a new score. Transforms, heads and thresholds stay fixed, so intervals omit training/model-choice/population uncertainty. There is no multiple-comparison correction or independence claim across ten repeated folds. The 4,260 ordinal-alias score rows represent only **142 unique development clips and 13 contributor groups**, reused by the selectors; they are not 4,260 independent observations. Every table's n denotes unknown groups, not clips.

The entire study ran integrated `c2b5354ffa5bcbeaab3a3bbf1f0d759ea06410ac` in 40.63 seconds with one BLAS thread, after the source/protocol commits. Inherited strict `_FrozenEncoder` and `_audio` guards made an encoder call or speech decoding fail. Existing cached features and frozen cohort digests were verified; no encoder, audio/model download, new source corpus, reference-text feature, test audio or benchmark/split change was used. Four synthetic controls covered train-only fitting, direct distance arithmetic, nearest-neighbor references, threshold orientation and shared bootstrap behavior before scoring.

This within-corpus class-withholding exercise retains the regional annotation and unequal-resolution limits of the original five-class cohort. Nearest neighbors and covariance distance may respond to contributor/channel/prompt differences as well as dialect. Sparse unknown accounts, source overlap and reused development selection prevent a thirty-target or overseas-community recognition claim. The results motivate genuinely new-community validation and show why confidence alone cannot substitute for missing regional data; they do not establish that all distance-based novelty methods fail.

Evidence: [aggregate audit/source hashes/transform dimensions/all intervals](audit.json), [30-row summary CSV](summary.csv), [ordinal-alias scores](anonymous-scores.csv), [standalone SVG](train-distance-novelty.svg), [QA and hashes](qa.json), [protocol](../../docs/methods/distance-novelty-protocol.md), [implementation](../../src/ptdialect/novelty_study.py), [confidence baseline](../open-set/README.md), [worldwide gaps](../coverage/README.md).

Reproduce only from integrated main with the existing caches and frozen baseline files:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=src \
.venv/bin/python -m ptdialect.novelty_study
```
