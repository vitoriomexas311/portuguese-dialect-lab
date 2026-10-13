# Measured downstream evidence

Plots contain only completed committed reference-backed measurements on exact separate cohorts. Model choice is retained from its existing DEV freeze, never selected here.

[Aggregate CSV](source-table.csv) and [source hashes/provenance](sources.json). Private transcripts and clip/account IDs are not exported.

[Aggregate paired source table](paired-table.csv). No new model or routing policy is selected from these comparisons.

## DEV routing diagnostic 969c3a9338ce23e8

![Routing diagnostic](routing-969c3a9338ce23e8/routing-diagnostics.png)

DEV quality-only replay on reused selection speakers. Oracle/wrong use reference labels and are nondeployable diagnostics; model-switch latency and English conditioning are unmeasured.

## DEV routing diagnostic 6e01054e3cfe5a2d

![Routing diagnostic](routing-6e01054e3cfe5a2d/routing-diagnostics.png)

DEV quality-only replay on reused selection speakers. Oracle/wrong use reference labels and are nondeployable diagnostics; model-switch latency and English conditioning are unmeasured.

## Held-out frozen ASR policy a97a6f60166ba936

![Actual frozen ASR policy](selected-asr-a97a6f60166ba936/selected-policy-asr.png)

Actual frozen DEV-selected ASR policy vs global generic on identical held-out speech; generic fallback is allowed per utterance. No test-based model/route/calibration changes.

## Held-out frozen ASR policy 4cedfdfae90be8ad

![Actual frozen ASR policy](selected-asr-4cedfdfae90be8ad/selected-policy-asr.png)

Actual frozen DEV-selected ASR policy vs global generic on identical held-out speech; generic fallback is allowed per utterance. No test-based model/route/calibration changes.

Only supplied actual sections are rendered. No resource probe, failed/partial batch, staged runtime, or unsupported future schema is treated as quality evidence.

Read speech, contributor accounts, corpus references, reused DEV selection and unaudited upstream pretraining limit interpretation. Lower WER does not establish dialect detection or English quality.

## Observed held-out outcome

The frozen national route is a **negative held-out result**: macro normalized WER **0.08463**, versus **0.05420** for global generic ASR on 195 clips from 18 source accounts. The stored selected-minus-generic difference is **+0.03043**, with the saved 1000-account-cluster percentile interval **[0.00487, 0.06432]**. Lower WER is better; the frozen route is retained and no test-based model/route selection changes.

For pt-BR, account-macro WER is 0.12871 for the route and 0.06785 for generic ASR. The pt-PT value is 0.04055 for both. These per-label descriptions add no new ablation or causal finding.

The five-region frozen winner is generic: both selected and baseline WER are **0.11991** on 98 clips/13 source accounts. The identical outputs are reused by construction; the stored zero difference/interval is not an independently demonstrated routing gain.

DEV routing replay uses 78 national or 142 regional clips and is separated from held-out evaluation. Oracle/wrong-label controls are reference-assisted diagnostics. The chart wording “paired1000-speaker” means 1000 bootstrap **resamples** of the stated18 or 13 source-account groups, not 1000 independent people. The actual group counts are shown in the figure titles.

[Rendering and join QA](QA.md).
