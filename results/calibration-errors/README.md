# Post-freeze calibration and error diagnostics

Exploratory posthoc diagnostic AFTER selection freezes; selected canonical seed42/10 reports only. No recalibration, threshold fitting, model selection, new training or predictions.

This report was declared after the three deployment choices were frozen. It describes their selected canonical seed42/ten-second predictions. It does not choose a new model, temperature, threshold, label budget or data view.

| Fixed task | Winner | Clips / account groups | Closed F1 | Deployed F1 | Deployed accuracy | Coverage | Partition ECE |
|---|---|---:|---:|---:|---:|---:|---:|
| National varieties | D38 | 195 / 18 | 0.8976 | 0.8936 | 0.9026 | 0.9883 | 0.0627 |
| Five regions (exploratory) | D27 | 99 / 13 | 0.4641 | 0.0000 | 0.0000 | 0.0000 | 0.1839 |
| Two broad regions | D27 | 57 / 10 | 0.5747 | 0.0000 | 0.0000 | 0.0000 | 0.1745 |

The stored fine and broad thresholds are 1.01 and accept no test clips. Their accepted-only accuracy is undefined; zero deployed F1/accuracy reflects abstentions on every reference, with the policies unchanged. The national policy retains its stored threshold and accepted coverage.

Saved closed/deployed weighted accuracy, macro-F1, balanced accuracy, per-class recall, confusion matrices and other original numeric metrics were recomputed from anonymous probabilities using the unchanged original metric implementation and checked to 1e−10. Saved acceptance decisions and the exact stored threshold were also checked.

![Account-weighted reliability](reliability.png)

Reliability uses ten predeclared equal-width confidence bins and maximum predicted-class probability. Each original test clip has inverse account clip-count weight; each account contributes total mass 1. The ECE is the bin-mass-weighted absolute confidence/accuracy gap. Bin mass is account weight, not the count of unique accounts in that bin; one account can contribute to several bins. Empty bins are unmeasured, not zero-accuracy bins. Temperature was fitted on DEV and is unchanged. The original saved ECE uses floating np.arange bin bounds, which can omit an exact decimal edge such as 0.6. The partition ECE shown here instead covers every prediction exactly once, while the legacy saved/recomputed ECE and difference are retained. This diagnostic correction changes no original result JSON or selection.

![Fixed-threshold risk and coverage diagnosis](risk-coverage.png)

Risk is 1 minus accepted-only account-weighted accuracy, using full-cohort weights restricted to accepted clips. It is undefined when nothing is accepted. Coverage is accepted weight divided by full-cohort weight. The starred point uses the unchanged stored DEV threshold. Other saved-confidence operating points are exploratory diagnostics: no threshold is optimized, selected, recommended or published as a replacement. Overall deployed accuracy/F1 count every abstention as an error, unlike accepted-only accuracy.

![Anonymous account errors](account-errors.png)

Bars show each account’s mean accepted-error and abstention fractions. Account ordinals use stable sorted anonymous keys; original keys are not exported again. Contributor accounts are grouping proxies, not verified unique people. The largest-quarter error share below is descriptive, not an estimate of a population subgroup effect. No worse-class claim or causal explanation follows.

| Task | Largest ceil(N/4) accounts | Share of account-mean deployed error |
|---|---:|---:|
| National varieties | 5 | 1.000 |
| Five regions (exploratory) | 4 | 0.308 |
| Two broad regions | 3 | 0.300 |

Partition-minus-legacy ECE differences on these actual selected reports: national=0, fine5=0, broad2=0. The synthetic boundary issue is preserved as a limitation of the old implementation; these actual differences determine whether any displayed diagnostic ECE differs.

## Scope, intervals and evidence

These are three different related tasks and trained-label resolutions, not independent confirmations. The five-region task remains exploratory, with sparse per-class accounts; national varieties and two broad regional self-reports do not establish thirty-dialect coverage. Test quality did not select these recipes, but this diagnostic itself is posthoc. Repeated research on DEV, public-corpus pretraining overlap, read speech, corpus self-report and grouping ambiguity remain.

Existing saved 1000-account-cluster F1 intervals are retained in the JSON as conditional uncertainty for the fixed recipe/cohort, not uncertainty for these reliability bins, curves or individual account bars. No new intervals, p-values, significance, universal calibration or open-set guarantees are computed. Shared data, source conditions and overlapping accounts prevent treating task totals as independent people.

The [complete source tables](source-tables.json), [reliability CSV](reliability.csv), [risk CSV](risk-coverage.csv), and [account-error CSV](account-errors.csv) pin every selected report and freeze SHA. Exact canonical report selection is via committed checkpoint metadata, then full freeze equality/status/seed42/10s/winner validation; no other test-quality reports are scanned. No audio, text, model artifact, private manifest or new prediction is read/generated.

- National varieties: [D38-test-s42-20261201T223324288340+0000](../../results/experiments/D38/D38-test-s42-20261201T223324288340+0000.json); evidence SHA `b762ffba9b222e38a00fd2c3c30e90a963f059320c8cddd439c4b29ac1de8701`, freeze SHA `19c591102bc1169b73666e088f25743a6748962ed42bb0c699715bb2568b48e5`.
- Five regions (exploratory): [D27-test-s42-20261201T220106894193+0000](../../results/experiments/D27/D27-test-s42-20261201T220106894193+0000.json); evidence SHA `242972833919289effff0c1fbed7847ff16cbbd9450e90d3ed540c5bc68a464b`, freeze SHA `1c1bbf209a99e3b417e610c2dacc71d494b99c20406b3bbdb9fe3e53582b2153`.
- Two broad regions: [D27-test-s42-20261201T220054546386+0000](../../results/experiments/D27/D27-test-s42-20261201T220054546386+0000.json); evidence SHA `ebccb5b37ac82520c7e49d0ce20c69b753b661d0799a30b05eded51191fe401b`, freeze SHA `7395a568b47dba0e3aa7d3935f23d0dc137b6604314e8cce52d301b4dc13da4c`.

```sh
PYTHONPATH=src .venv/bin/python -m ptdialect.calibration_error_report
```
