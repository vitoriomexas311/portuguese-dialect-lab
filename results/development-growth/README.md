# DEV-only training-label and data-growth evidence

More labels did not consistently improve saved DEV scores. This report preserves the already committed choices and never uses test outcomes. The 18 full-label and 3 TRAIN-append results are single-seed ten-second comparisons, not 21 new methods.

![Label budget comparisons](label-budget-dev.png)

## Frozen DEV choices

| Cohort | Recorded choice | Label budget | Labeled clips / account groups | DEV macro-F1 |
|---|---|---:|---:|---:|
| national | D38 | 1.0 | 534 / 51 | 0.990565 |
| broad2 | D27 | 1.0 | 272 / 27 | 0.780610 |
| fine5 | D27 | 0.8 | 327 / 29 | 0.514838 |

The final nine-variant fine choice selected original data, D27, budget 0.8 (0.514838). These are recorded validation choices under the original <.005 macro-F1 qualified uncached-inference-cost near-tie rule. Unknown cost cannot win a speed tie; identical-recipe budget costs use the same fixed head-cost estimate. The reporter verifies the evidence checksum but does not rerank candidates or recompute the choice.

## Matched full-development points

| Cohort | Recipe | .8 F1 | 1.0 F1 | Difference 1.0−.8 | Shared DEV clips / groups |
|---|---|---:|---:|---:|---:|
| broad2 | D27 | 0.778862 | 0.780610 | +0.001749 | 114 / 10 |
| broad2 | D02 | 0.700535 | 0.683285 | -0.017250 | 114 / 10 |
| broad2 | D33 | 0.699942 | 0.765983 | +0.066041 | 114 / 10 |
| fine5 | D27 | 0.514838 | 0.364715 | -0.150123 | 142 / 13 |
| fine5 | D36 | 0.502717 | 0.436495 | -0.066222 | 142 / 13 |
| fine5 | D38 | 0.469171 | 0.372177 | -0.096994 | 142 / 13 |
| national | D38 | 0.983654 | 0.990565 | +0.006911 | 114 / 18 |
| national | D34 | 0.977488 | 0.968202 | -0.009285 | 114 / 18 |
| national | D11 | 0.968202 | 0.961668 | -0.006534 | 114 / 18 |

## Screening populations are not the fullDEV populations

- broad2: screening caps 150/50 used 234 labeled train clips/21 groups and 82 DEV clips. Full caps 10000/10000 use 246 labeled train clips/21 groups at .8 and 114 DEV clips/10 groups. Added/removed DEV clips: 32/0.
- fine5: screening caps 150/50 used 327 labeled train clips/29 groups and 142 DEV clips. Full caps 10000/10000 use 327 labeled train clips/29 groups at .8 and 142 DEV clips/13 groups. Added/removed DEV clips: 0/0.
- national: screening caps 150/50 used 236 labeled train clips/41 groups and 79 DEV clips. Full caps 10000/10000 use 429 labeled train clips/41 groups at .8 and 114 DEV clips/18 groups. Added/removed DEV clips: 35/0.

National 79-screen to 114-fullDEV and broad 82-screen to 114-fullDEV changes must not be interpreted as causal gains from labels or methods. No unmatched screening quality scores are combined with these fullDEV points. Fine .8 has the same 327 train / 142 DEV IDs as its screen. Group budgets are not exact clip/audio fractions: for example broad .8 uses 246/272 available train clips while holding out six of 27 training accounts.

![Training-only data comparison](train-data-dev.png)

## Matched TRAIN append: labels 1.0 only

| Fine recipe | Original 416 F1 | Augmented 442 F1 | Difference |
|---|---:|---:|---:|
| D27 | 0.364715 | 0.477231 | +0.112516 |
| D36 | 0.436495 | 0.468929 | +0.032433 |
| D38 | 0.372177 | 0.392233 | +0.020056 |

Only 26 clips / 14 task-new accounts / 2.39 cropped minutes were appended. Original 657 record bytes/splits and full 142 DEV membership were preserved. This comparison holds all labels 1.0 on both sides; no .8 speaker-mask rerandomization changes which old accounts are known. The original .8 winner is a separate budget condition, not the control in the append table. All original 99 test examples are shared across views; no independent test population was created.

![Saved per-label recall changes](per-label-dev.png)

Per-label values are saved recall, not invented per-label F1. [Per-label CSV](per-label-recall.csv) includes each label’s training clips/groups/audio and DEV support, with every source evidence SHA. [Annotation proxy CSV](annotation-proxies.csv) gives clips, account groups and original/cropped audio. These are existing-source annotation-effort proxies, not measured annotator labor, spending or genuinely new human labels.

## Limits and reproducibility

Selection reused DEV in two adaptive stages: shortlist screening, then label-budget/data-view decisions. Fine DEV has only 13 accounts (two/three per label), broad 10 and national 18. No formal CI, p-value, causal/generalization effect, new method count or accuracy claim for overseas/unsupported targets follows. Source labels remain self-report; account groups are not verified independent people. Related data and differing label resolution prevent pooling cohort scores. Canonical test outcomes are deliberately absent.

Each point is backed by its committed run JSON and SHA-256 in [DEV CSV](dev-points.csv) and [complete source tables](source-tables.json). The JSON also preserves every original choice/cost qualification, recipe/pin/routing and exact training/evaluation digest. No audio, model artifact, English/reference file, private ID index or test result was read. Source paths and hashes are the reproducibility boundary.

```sh
PYTHONPATH=src .venv/bin/python -m ptdialect.development_growth_report
```
