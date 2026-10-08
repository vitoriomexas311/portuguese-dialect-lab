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
| D27 Late multi-encoder fusion | 0.514838 | registered/default recipe | 0.349684 | [D27-dev-s42-20261201T182806859006+0000](../../experiments/D27/D27-dev-s42-20261201T182806859006+0000.json) |
| D36 Speaker-balanced multi-encoder fusion | 0.502717 | adaptive follow-up | 0.349685 | [D36-dev-s42-20261201T192158589547+0000](../../experiments/D36/D36-dev-s42-20261201T192158589547+0000.json) |
| D38 Fixed four-encoder probability fusion | 0.469171 | adaptive follow-up | 0.361199 | [D38-dev-s42-20261201T203615454056+0000](../../experiments/D38/D38-dev-s42-20261201T203615454056+0000.json) |
| D29 Paired feature-perturbation consistency | 0.424806 | registered/default recipe | 0.105612 | [D29-dev-s42-20261201T182811778714+0000](../../experiments/D29/D29-dev-s42-20261201T182811778714+0000.json) |
| D25 Early acoustic-text fusion | 0.423985 | registered/default recipe | unknown | [D25-dev-s42-20261201T194105756522+0000](../../experiments/D25/D25-dev-s42-20261201T194105756522+0000.json) |
| D26 Late acoustic-text fusion | 0.418612 | registered/default recipe | unknown | [D26-dev-s42-20261201T194108463793+0000](../../experiments/D26/D26-dev-s42-20261201T194108463793+0000.json) |
| D02 MFCC RBF SVM | 0.415719 | registered/default recipe | 0.000720 | [D02-dev-s42-20261201T175337820616+0000](../../experiments/D02/D02-dev-s42-20261201T175337820616+0000.json) |
| D11 Whisper encoder linear probe | 0.394262 | registered/default recipe | 0.196373 | [D11-dev-s42-20261201T180514951002+0000](../../experiments/D11/D11-dev-s42-20261201T180514951002+0000.json) |
| D06 Log-mel TDNN | 0.382775 | registered/default recipe | 0.000604 | [D06-dev-s42-20261201T175424490783+0000](../../experiments/D06/D06-dev-s42-20261201T175424490783+0000.json) |
| D09 WavLM linear probe | 0.380710 | registered/default recipe | 0.047700 | [D09-dev-s42-20261201T180100160322+0000](../../experiments/D09/D09-dev-s42-20261201T180100160322+0000.json) |
| D01 MFCC Gaussian mixtures | 0.359311 | registered/default recipe | 0.000716 | [D01-dev-s42-20261201T175331976171+0000](../../experiments/D01/D01-dev-s42-20261201T175331976171+0000.json) |
| D14 XLS-R temporal attention | 0.357162 | registered/default recipe | 0.101483 | [D14-dev-s42-20261201T182322393117+0000](../../experiments/D14/D14-dev-s42-20261201T182322393117+0000.json) |
| D10 HuBERT linear probe | 0.356160 | registered/default recipe | 0.043755 | [D10-dev-s42-20261201T180312675492+0000](../../experiments/D10/D10-dev-s42-20261201T180312675492+0000.json) |
| D35 Whisper encoder LoRA detector | 0.355585 | adaptive follow-up | unknown | [D35-train-s42-20261201T183732545323+0000](../../experiments/D35/D35-train-s42-20261201T183732545323+0000.json) |
| D03 Prosodic gradient boosting | 0.345195 | registered/default recipe | 0.002616 | [D03-dev-s42-20261201T175339823389+0000](../../experiments/D03/D03-dev-s42-20261201T175339823389+0000.json) |
| D07 Wav2Vec2 linear probe | 0.340313 | registered/default recipe | 0.036886 | [D07-dev-s42-20261201T175433673556+0000](../../experiments/D07/D07-dev-s42-20261201T175433673556+0000.json) |
| D31 ECAPA speaker-representation probe | 0.335367 | registered/default recipe | 0.014429 | [D31-dev-s42-20261201T195719512521+0000](../../experiments/D31/D31-dev-s42-20261201T195719512521+0000.json) |
| D16 Supervised contrastive projection | 0.332196 | registered/default recipe | 0.105612 | [D16-dev-s42-20261201T182800163122+0000](../../experiments/D16/D16-dev-s42-20261201T182800163122+0000.json) |
| D37 Qwen3-ASR audio-tower linear probe | 0.324384 | adaptive follow-up | 0.011514 | [D37-dev-s42-20261201T195006579961+0000](../../experiments/D37/D37-dev-s42-20261201T195006579961+0000.json) |
| D32 WavLM shrinkage LDA | 0.323713 | adaptive follow-up | 0.047700 | [D32-dev-s42-20261201T182817630885+0000](../../experiments/D32/D32-dev-s42-20261201T182817630885+0000.json) |
| D12 XLS-R statistical pooling | 0.316649 | registered/default recipe | 0.105611 | [D12-dev-s42-20261201T181354240508+0000](../../experiments/D12/D12-dev-s42-20261201T181354240508+0000.json) |
| D15 XLS-R nearest prototypes | 0.310506 | registered/default recipe | 0.105612 | [D15-dev-s42-20261201T182757770891+0000](../../experiments/D15/D15-dev-s42-20261201T182757770891+0000.json) |
| D30 Confidence-filtered self-training | 0.292281 | registered/default recipe | 0.105612 | [D30-dev-s42-20261201T182815200952+0000](../../experiments/D30/D30-dev-s42-20261201T182815200952+0000.json) |
| D08 XLS-R linear probe | 0.288260 | registered/default recipe | 0.105712 | [D08-dev-s42-20261201T175616814941+0000](../../experiments/D08/D08-dev-s42-20261201T175616814941+0000.json) |
| D13 Learned XLS-R layer weighting | 0.269682 | registered/default recipe | 0.106113 | [D13-dev-s42-20261201T181837367285+0000](../../experiments/D13/D13-dev-s42-20261201T181837367285+0000.json) |
| D33 WavLM RBF SVM | 0.259301 | adaptive follow-up | 0.047738 | [D33-dev-s42-20261201T182820752096+0000](../../experiments/D33/D33-dev-s42-20261201T182820752096+0000.json) |
| D23 Recognized phone n-grams | 0.248413 | registered/default recipe | unknown | [D23-dev-s42-20261201T195300919187+0000](../../experiments/D23/D23-dev-s42-20261201T195300919187+0000.json) |
| D04 Combined acoustic random forest | 0.248087 | registered/default recipe | 0.003327 | [D04-dev-s42-20261201T175351057764+0000](../../experiments/D04/D04-dev-s42-20261201T175351057764+0000.json) |
| D05 Log-mel CNN | 0.236825 | registered/default recipe | 0.000648 | [D05-dev-s42-20261201T175403937571+0000](../../experiments/D05/D05-dev-s42-20261201T175403937571+0000.json) |
| D22 ASR word n-grams | 0.235757 | registered/default recipe | unknown | [D22-dev-s42-20261201T194103777138+0000](../../experiments/D22/D22-dev-s42-20261201T194103777138+0000.json) |
| D34 Speaker-grouped learned encoder stacking | 0.214426 | adaptive follow-up | 0.349684 | [D34-dev-s42-20261201T182823289278+0000](../../experiments/D34/D34-dev-s42-20261201T182823289278+0000.json) |
| D28 Train-pool graph propagation | 0.202123 | registered/default recipe | 0.105619 | [D28-dev-s42-20261201T182809575115+0000](../../experiments/D28/D28-dev-s42-20261201T182809575115+0000.json) |
| D24 Acoustic-unit n-grams | 0.190987 | registered/default recipe | 0.101485 | [D24-dev-s42-20261201T182803606857+0000](../../experiments/D24/D24-dev-s42-20261201T182803606857+0000.json) |
| D21 ASR character n-grams | 0.189913 | registered/default recipe | unknown | [D21-dev-s42-20261201T194101555210+0000](../../experiments/D21/D21-dev-s42-20261201T194101555210+0000.json) |

Confidence curves default to uncalibrated unless an explicit saved status identifies scaling. Temperature scaling is not an out-of-distribution guarantee. Cost estimates exclude decoding/loading and remain unknown when timing provenance is missing or incompatible; cached feature wall time is never deployment latency.

## All saved validation attempts

| Method | Status | Macro-F1 | Configuration | Evidence |
|---|---|---:|---|---|
| D01 | completed | 0.359311 | registered/default recipe | [D01-dev-s42-20261201T175331976171+0000](../../experiments/D01/D01-dev-s42-20261201T175331976171+0000.json) |
| D02 | completed | 0.415719 | registered/default recipe | [D02-dev-s42-20261201T175337820616+0000](../../experiments/D02/D02-dev-s42-20261201T175337820616+0000.json) |
| D03 | completed | 0.345195 | registered/default recipe | [D03-dev-s42-20261201T175339823389+0000](../../experiments/D03/D03-dev-s42-20261201T175339823389+0000.json) |
| D04 | completed | 0.248087 | registered/default recipe | [D04-dev-s42-20261201T175351057764+0000](../../experiments/D04/D04-dev-s42-20261201T175351057764+0000.json) |
| D05 | completed | 0.236825 | registered/default recipe | [D05-dev-s42-20261201T175403937571+0000](../../experiments/D05/D05-dev-s42-20261201T175403937571+0000.json) |
| D06 | completed | 0.382775 | registered/default recipe | [D06-dev-s42-20261201T175424490783+0000](../../experiments/D06/D06-dev-s42-20261201T175424490783+0000.json) |
| D07 | completed | 0.340313 | registered/default recipe | [D07-dev-s42-20261201T175433673556+0000](../../experiments/D07/D07-dev-s42-20261201T175433673556+0000.json) |
| D08 | completed | 0.288260 | registered/default recipe | [D08-dev-s42-20261201T175616814941+0000](../../experiments/D08/D08-dev-s42-20261201T175616814941+0000.json) |
| D09 | completed | 0.380710 | registered/default recipe | [D09-dev-s42-20261201T180100160322+0000](../../experiments/D09/D09-dev-s42-20261201T180100160322+0000.json) |
| D10 | completed | 0.356160 | registered/default recipe | [D10-dev-s42-20261201T180312675492+0000](../../experiments/D10/D10-dev-s42-20261201T180312675492+0000.json) |
| D11 | completed | 0.394262 | registered/default recipe | [D11-dev-s42-20261201T180514951002+0000](../../experiments/D11/D11-dev-s42-20261201T180514951002+0000.json) |
| D11 | invalid_provenance | unmeasured | checkpoint variant {"whisper": "openai/whisper-medium"} | [D11-dev-s42-20261201T204018955509+0000](../../experiments/D11/D11-dev-s42-20261201T204018955509+0000.json) |
| D11 | completed | 0.255576 | checkpoint variant {"whisper": "openai/whisper-medium"} | [D11-dev-s42-20261201T211236159244+0000](../../experiments/D11/D11-dev-s42-20261201T211236159244+0000.json) |
| D11 | completed | 0.327262 | parameter override {"C": 0.01}; checkpoint variant {"whisper": "openai/whisper-medium"} | [D11-dev-s42-20261201T212319537876+0000](../../experiments/D11/D11-dev-s42-20261201T212319537876+0000.json) |
| D12 | completed | 0.316649 | registered/default recipe | [D12-dev-s42-20261201T181354240508+0000](../../experiments/D12/D12-dev-s42-20261201T181354240508+0000.json) |
| D13 | completed | 0.269682 | registered/default recipe | [D13-dev-s42-20261201T181837367285+0000](../../experiments/D13/D13-dev-s42-20261201T181837367285+0000.json) |
| D14 | completed | 0.357162 | registered/default recipe | [D14-dev-s42-20261201T182322393117+0000](../../experiments/D14/D14-dev-s42-20261201T182322393117+0000.json) |
| D15 | completed | 0.310506 | registered/default recipe | [D15-dev-s42-20261201T182757770891+0000](../../experiments/D15/D15-dev-s42-20261201T182757770891+0000.json) |
| D16 | completed | 0.332196 | registered/default recipe | [D16-dev-s42-20261201T182800163122+0000](../../experiments/D16/D16-dev-s42-20261201T182800163122+0000.json) |
| D21 | completed | 0.189913 | registered/default recipe | [D21-dev-s42-20261201T194101555210+0000](../../experiments/D21/D21-dev-s42-20261201T194101555210+0000.json) |
| D22 | completed | 0.235757 | registered/default recipe | [D22-dev-s42-20261201T194103777138+0000](../../experiments/D22/D22-dev-s42-20261201T194103777138+0000.json) |
| D23 | completed | 0.248413 | registered/default recipe | [D23-dev-s42-20261201T195300919187+0000](../../experiments/D23/D23-dev-s42-20261201T195300919187+0000.json) |
| D24 | completed | 0.190987 | registered/default recipe | [D24-dev-s42-20261201T182803606857+0000](../../experiments/D24/D24-dev-s42-20261201T182803606857+0000.json) |
| D25 | completed | 0.423985 | registered/default recipe | [D25-dev-s42-20261201T194105756522+0000](../../experiments/D25/D25-dev-s42-20261201T194105756522+0000.json) |
| D26 | completed | 0.418612 | registered/default recipe | [D26-dev-s42-20261201T194108463793+0000](../../experiments/D26/D26-dev-s42-20261201T194108463793+0000.json) |
| D27 | completed | 0.514838 | registered/default recipe | [D27-dev-s42-20261201T182806859006+0000](../../experiments/D27/D27-dev-s42-20261201T182806859006+0000.json) |
| D27 | completed | 0.479183 | parameter override {"C": 0.001} | [D27-dev-s42-20261201T194135783449+0000](../../experiments/D27/D27-dev-s42-20261201T194135783449+0000.json) |
| D28 | completed | 0.202123 | registered/default recipe | [D28-dev-s42-20261201T182809575115+0000](../../experiments/D28/D28-dev-s42-20261201T182809575115+0000.json) |
| D29 | completed | 0.424806 | registered/default recipe | [D29-dev-s42-20261201T182811778714+0000](../../experiments/D29/D29-dev-s42-20261201T182811778714+0000.json) |
| D30 | completed | 0.292281 | registered/default recipe | [D30-dev-s42-20261201T182815200952+0000](../../experiments/D30/D30-dev-s42-20261201T182815200952+0000.json) |
| D31 | completed | 0.335367 | registered/default recipe | [D31-dev-s42-20261201T195719512521+0000](../../experiments/D31/D31-dev-s42-20261201T195719512521+0000.json) |
| D32 | completed | 0.323713 | adaptive follow-up | [D32-dev-s42-20261201T182817630885+0000](../../experiments/D32/D32-dev-s42-20261201T182817630885+0000.json) |
| D33 | completed | 0.259301 | adaptive follow-up | [D33-dev-s42-20261201T182820752096+0000](../../experiments/D33/D33-dev-s42-20261201T182820752096+0000.json) |
| D34 | completed | 0.214426 | adaptive follow-up | [D34-dev-s42-20261201T182823289278+0000](../../experiments/D34/D34-dev-s42-20261201T182823289278+0000.json) |
| D35 | completed | 0.355585 | adaptive follow-up | [D35-train-s42-20261201T183732545323+0000](../../experiments/D35/D35-train-s42-20261201T183732545323+0000.json) |
| D36 | completed | 0.502717 | adaptive follow-up | [D36-dev-s42-20261201T192158589547+0000](../../experiments/D36/D36-dev-s42-20261201T192158589547+0000.json) |
| D37 | completed | 0.324384 | adaptive follow-up | [D37-dev-s42-20261201T195006579961+0000](../../experiments/D37/D37-dev-s42-20261201T195006579961+0000.json) |
| D38 | completed | 0.469171 | adaptive follow-up | [D38-dev-s42-20261201T203615454056+0000](../../experiments/D38/D38-dev-s42-20261201T203615454056+0000.json) |
