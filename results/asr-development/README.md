# Measured downstream evidence

Plots contain only completed committed reference-backed measurements on exact separate cohorts. Model choice is retained from its existing DEV freeze, never selected here.

All five candidates actually ran locally with verified Metal execution. The selection metric averages normalized word-error rate within each contributor, then within each supplied label, then across labels. Lower is better. Corpus WER is a separate secondary metric.

| Model | Brazil/Portugal: 78 DEV clips, 18 accounts | Five regional labels: 142 DEV clips, 13 accounts |
|---|---:|---:|
| Whisper large-v3 | **7.35%** | 24.31% |
| Whisper medium | 9.57% | 22.54% |
| Parakeet TDT v3 | 7.91% | **20.96%** |
| Qwen3-ASR-0.6B | 19.26% | 22.53% |
| Whisper small | 16.41% | 25.52% |

Bold marks the existing development-selected global model, not a test-selected winner. These are different populations; differences between the two columns cannot establish a causal dialect effect. The [completed regional source/reference audit](../data/regional-reference-audit/DIAGNOSIS.md) found that one account with one six-word recording receives half the weight within one subgroup. Source joins, hashes, headers and format checks passed; the recording's error cause remains unadjudicated. No clip was removed or reference corrected to improve these scores.

This aggregate retains its original v1 plan bindings. The prospective [country v2 plan](../asr-conditioning/national-plan.v2.json) and [regional v2 plan](../asr-conditioning/fine5-plan.v2.json) correct only a descriptive calibration-record field in a downstream binding helper. Their cohort, runtime, generic hypotheses, metrics, global/prompt choices and routes were verified identical to v1. This is not a recalibration or a new model comparison.

[Aggregate CSV](source-table.csv) and [source hashes/provenance](sources.json). Private transcripts and clip/account IDs are not exported.

[Aggregate paired source table](paired-table.csv). No new model or routing policy is selected from these comparisons.

## Brazil/Portugal development comparison

![Actual five-candidate generic ASR](39ef5af6dd640cdb/generic-asr.png)

DEV-selected global retained; paired intervals reuse selection speakers, are descriptive, and do not correct adaptive selection bias.

![Matched paired differences](39ef5af6dd640cdb/generic-paired.png)

## Five-label regional development comparison

![Actual five-candidate generic ASR](46f193099ab01c1f/generic-asr.png)

DEV-selected global retained; paired intervals reuse selection speakers, are descriptive, and do not correct adaptive selection bias.

![Matched paired differences](46f193099ab01c1f/generic-paired.png)

Only supplied actual sections are rendered. No resource probe, failed/partial batch, staged runtime, or unsupported future schema is treated as quality evidence.

Read speech, contributor accounts, corpus references, reused DEV selection and unaudited upstream pretraining limit interpretation. Lower WER does not establish dialect detection or English quality.
