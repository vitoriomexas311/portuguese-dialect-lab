# Validation cohort 709f143c479d6da7

Regional self-report classification; label overlap and small contributor groups limit geographic interpretation.

Labels: `pt-BR-sao_paulo_state_self_report`, `pt-BR-south_self_report`.

Track `primary`; duration cap 10 s; seed 42; labeled fraction 0.8.

Saved evaluation accounts: [10]; clips: [82]; training accounts: [21].

Per-label evaluation accounts from saved prediction metadata: `{"pt-BR-sao_paulo_state_self_report": 5, "pt-BR-south_self_report": 5}`. Empty means unrecorded. Accounts are supplied contributor groups, not independently verified real-person identities.

Evaluation digest `de37f431d6ad441a864dd9887e9086699d1544f55d91d9f5ecf994d75bd16571`; training digest `01ba469283c1604ce5d5bbf38ca1dc21068be963278eba3453c9eb44b26d639c`.

Only exact labels, evaluation/training IDs, duration, fraction, seed and track are compared. Conflicting recorded portable dataset identities are additionally separated. These results cannot be generalized to unrepresented Portuguese varieties or a different source collection.

[JSON source table](source-table.json) · [CSV source table](source-table.csv)

![Matched validation comparison](comparison.png)

[Vector figure](comparison.svg)

## One validation configuration per method

The highest observed validation configuration within each method supplies its point. Parameter variants and adaptive follow-ups are marked; they do not increase independent method counts. This presentation does not replace the campaign's frozen accuracy/speed tie policy.

| Method | Macro-F1 | Configuration | Estimated compute RTF | Selected evidence |
|---|---:|---|---:|---|
| D27 Late multi-encoder fusion | 0.778636 | registered/default recipe | 0.349685 | [D27-dev-s42-20261201T201630743735+0000](../../experiments/D27/D27-dev-s42-20261201T201630743735+0000.json) |
| D02 MFCC RBF SVM | 0.715639 | registered/default recipe | 0.000717 | [D02-dev-s42-20261201T200848313877+0000](../../experiments/D02/D02-dev-s42-20261201T200848313877+0000.json) |
| D33 WavLM RBF SVM | 0.705862 | adaptive follow-up | 0.047720 | [D33-dev-s42-20261201T201636453561+0000](../../experiments/D33/D33-dev-s42-20261201T201636453561+0000.json) |
| D12 XLS-R statistical pooling | 0.697327 | registered/default recipe | 0.105612 | [D12-dev-s42-20261201T201552805336+0000](../../experiments/D12/D12-dev-s42-20261201T201552805336+0000.json) |
| D09 WavLM linear probe | 0.678397 | registered/default recipe | 0.047700 | [D09-dev-s42-20261201T200852928938+0000](../../experiments/D09/D09-dev-s42-20261201T200852928938+0000.json) |
| D32 WavLM shrinkage LDA | 0.642219 | adaptive follow-up | 0.047700 | [D32-dev-s42-20261201T201633359085+0000](../../experiments/D32/D32-dev-s42-20261201T201633359085+0000.json) |
| D11 Whisper encoder linear probe | 0.632768 | registered/default recipe | 0.196373 | [D11-dev-s42-20261201T201008622050+0000](../../experiments/D11/D11-dev-s42-20261201T201008622050+0000.json) |
| D37 Qwen3-ASR audio-tower linear probe | 0.580702 | adaptive follow-up | 0.009688 | [D37-dev-s42-20261201T201641205169+0000](../../experiments/D37/D37-dev-s42-20261201T201641205169+0000.json) |
| D34 Speaker-grouped learned encoder stacking | 0.577840 | adaptive follow-up | 0.349685 | [D34-dev-s42-20261201T201638694924+0000](../../experiments/D34/D34-dev-s42-20261201T201638694924+0000.json) |

Confidence curves default to uncalibrated unless an explicit saved status identifies scaling. Temperature scaling is not an out-of-distribution guarantee. Cost estimates exclude decoding/loading and remain unknown when timing provenance is missing or incompatible; cached feature wall time is never deployment latency.

## All saved validation attempts

| Method | Status | Macro-F1 | Configuration | Evidence |
|---|---|---:|---|---|
| D02 | completed | 0.715639 | registered/default recipe | [D02-dev-s42-20261201T200848313877+0000](../../experiments/D02/D02-dev-s42-20261201T200848313877+0000.json) |
| D09 | completed | 0.678397 | registered/default recipe | [D09-dev-s42-20261201T200852928938+0000](../../experiments/D09/D09-dev-s42-20261201T200852928938+0000.json) |
| D11 | completed | 0.632768 | registered/default recipe | [D11-dev-s42-20261201T201008622050+0000](../../experiments/D11/D11-dev-s42-20261201T201008622050+0000.json) |
| D12 | completed | 0.697327 | registered/default recipe | [D12-dev-s42-20261201T201552805336+0000](../../experiments/D12/D12-dev-s42-20261201T201552805336+0000.json) |
| D27 | completed | 0.778636 | registered/default recipe | [D27-dev-s42-20261201T201630743735+0000](../../experiments/D27/D27-dev-s42-20261201T201630743735+0000.json) |
| D32 | completed | 0.642219 | adaptive follow-up | [D32-dev-s42-20261201T201633359085+0000](../../experiments/D32/D32-dev-s42-20261201T201633359085+0000.json) |
| D33 | completed | 0.705862 | adaptive follow-up | [D33-dev-s42-20261201T201636453561+0000](../../experiments/D33/D33-dev-s42-20261201T201636453561+0000.json) |
| D34 | completed | 0.577840 | adaptive follow-up | [D34-dev-s42-20261201T201638694924+0000](../../experiments/D34/D34-dev-s42-20261201T201638694924+0000.json) |
| D37 | completed | 0.580702 | adaptive follow-up | [D37-dev-s42-20261201T201641205169+0000](../../experiments/D37/D37-dev-s42-20261201T201641205169+0000.json) |
