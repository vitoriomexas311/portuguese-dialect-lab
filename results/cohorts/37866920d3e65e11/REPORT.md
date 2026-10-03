# Validation cohort 37866920d3e65e11

Regional self-report classification; label overlap and small contributor groups limit geographic interpretation.

Labels: `pt-BR-interior_sp`, `pt-BR-minas_gerais`, `pt-BR-nordeste`, `pt-BR-rio_janeiro`, `pt-BR-sao_paulo`.

Track `exploratory`; duration cap 10 s; seed 42; labeled fraction 0.8.

Saved evaluation accounts: [13]; clips: [142]; training accounts: [29].

Per-label evaluation accounts from saved prediction metadata: `{"pt-BR-interior_sp": 2, "pt-BR-minas_gerais": 3, "pt-BR-nordeste": 3, "pt-BR-rio_janeiro": 3, "pt-BR-sao_paulo": 2}`. Empty means unrecorded. Accounts are supplied contributor groups, not independently verified real-person identities.

Evaluation digest `72556a174eafc14759a24edf417a24465f55d1a3d52b2e46fedf8dfd2e97be1e`; training digest `ed67d8b6c5d9f5c112c98cd1f43ddc133476a13131e88782e15014f04bc79655`.

Only exact labels, evaluation/training IDs, duration, fraction, seed and track are compared. Conflicting recorded portable dataset identities are additionally separated. These results cannot be generalized to unrepresented Portuguese varieties or a different source collection.

[JSON source table](source-table.json) · [CSV source table](source-table.csv)

![Matched validation comparison](comparison.png)

[Vector figure](comparison.svg)

## One validation configuration per method

The highest observed validation configuration within each method supplies its point. Parameter variants and adaptive follow-ups are marked; they do not increase independent method counts. This presentation does not replace the campaign's frozen accuracy/speed tie policy.

| Method | Macro-F1 | Configuration | Estimated compute RTF | Selected evidence |
|---|---:|---|---:|---|
| D02 MFCC RBF SVM | 0.415719 | registered/default recipe | 0.000720 | [D02-dev-s42-20261201T175337820616+0000](../../experiments/D02/D02-dev-s42-20261201T175337820616+0000.json) |
| D06 Log-mel TDNN | 0.382775 | registered/default recipe | 0.000604 | [D06-dev-s42-20261201T175424490783+0000](../../experiments/D06/D06-dev-s42-20261201T175424490783+0000.json) |
| D09 WavLM linear probe | 0.380710 | registered/default recipe | unknown | [D09-dev-s42-20261201T180100160322+0000](../../experiments/D09/D09-dev-s42-20261201T180100160322+0000.json) |
| D01 MFCC Gaussian mixtures | 0.359311 | registered/default recipe | 0.000716 | [D01-dev-s42-20261201T175331976171+0000](../../experiments/D01/D01-dev-s42-20261201T175331976171+0000.json) |
| D10 HuBERT linear probe | 0.356160 | registered/default recipe | unknown | [D10-dev-s42-20261201T180312675492+0000](../../experiments/D10/D10-dev-s42-20261201T180312675492+0000.json) |
| D03 Prosodic gradient boosting | 0.345195 | registered/default recipe | 0.002616 | [D03-dev-s42-20261201T175339823389+0000](../../experiments/D03/D03-dev-s42-20261201T175339823389+0000.json) |
| D07 Wav2Vec2 linear probe | 0.340313 | registered/default recipe | unknown | [D07-dev-s42-20261201T175433673556+0000](../../experiments/D07/D07-dev-s42-20261201T175433673556+0000.json) |
| D08 XLS-R linear probe | 0.288260 | registered/default recipe | unknown | [D08-dev-s42-20261201T175616814941+0000](../../experiments/D08/D08-dev-s42-20261201T175616814941+0000.json) |
| D04 Combined acoustic random forest | 0.248087 | registered/default recipe | 0.003327 | [D04-dev-s42-20261201T175351057764+0000](../../experiments/D04/D04-dev-s42-20261201T175351057764+0000.json) |
| D05 Log-mel CNN | 0.236825 | registered/default recipe | 0.000648 | [D05-dev-s42-20261201T175403937571+0000](../../experiments/D05/D05-dev-s42-20261201T175403937571+0000.json) |

Confidence curves default to uncalibrated unless an explicit saved status identifies scaling. Temperature scaling is not an out-of-distribution guarantee. Cost estimates exclude decoding/loading and remain unknown when timing provenance is missing or incompatible; cached feature wall time is never deployment latency.

## All saved validation attempts

| Method | Status | Macro-F1 | Parameters | Evidence |
|---|---|---:|---|---|
| D01 | completed | 0.359311 | `{}` | [D01-dev-s42-20261201T175331976171+0000](../../experiments/D01/D01-dev-s42-20261201T175331976171+0000.json) |
| D02 | completed | 0.415719 | `{}` | [D02-dev-s42-20261201T175337820616+0000](../../experiments/D02/D02-dev-s42-20261201T175337820616+0000.json) |
| D03 | completed | 0.345195 | `{}` | [D03-dev-s42-20261201T175339823389+0000](../../experiments/D03/D03-dev-s42-20261201T175339823389+0000.json) |
| D04 | completed | 0.248087 | `{}` | [D04-dev-s42-20261201T175351057764+0000](../../experiments/D04/D04-dev-s42-20261201T175351057764+0000.json) |
| D05 | completed | 0.236825 | `{}` | [D05-dev-s42-20261201T175403937571+0000](../../experiments/D05/D05-dev-s42-20261201T175403937571+0000.json) |
| D06 | completed | 0.382775 | `{}` | [D06-dev-s42-20261201T175424490783+0000](../../experiments/D06/D06-dev-s42-20261201T175424490783+0000.json) |
| D07 | completed | 0.340313 | `{}` | [D07-dev-s42-20261201T175433673556+0000](../../experiments/D07/D07-dev-s42-20261201T175433673556+0000.json) |
| D08 | completed | 0.288260 | `{}` | [D08-dev-s42-20261201T175616814941+0000](../../experiments/D08/D08-dev-s42-20261201T175616814941+0000.json) |
| D09 | completed | 0.380710 | `{}` | [D09-dev-s42-20261201T180100160322+0000](../../experiments/D09/D09-dev-s42-20261201T180100160322+0000.json) |
| D10 | completed | 0.356160 | `{}` | [D10-dev-s42-20261201T180312675492+0000](../../experiments/D10/D10-dev-s42-20261201T180312675492+0000.json) |
