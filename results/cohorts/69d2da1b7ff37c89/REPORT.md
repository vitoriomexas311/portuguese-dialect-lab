# Validation cohort 69d2da1b7ff37c89

Coarse national-variety classification; this does not validate fine Portuguese dialect coverage.

Labels: `pt-BR`, `pt-PT`.

Track `primary`; duration cap 10 s; seed 42; labeled fraction 0.8.

Saved evaluation accounts: [18]; clips: [79]; training accounts: [41].

Per-label evaluation accounts from saved prediction metadata: `{"pt-BR": 12, "pt-PT": 6}`. Empty means unrecorded. Accounts are supplied contributor groups, not independently verified real-person identities.

Evaluation digest `b3fbaa6d7e91742be5f47d5ec271e957375c30637f766cb3a52014bbdc1bb2fa`; training digest `b934b36c4bee6deb5f65c861c2cf949e14d0386c685084984268b0f140a3d564`.

Only exact labels, evaluation/training IDs, duration, fraction, seed and track are compared. Conflicting recorded portable dataset identities are additionally separated. These results cannot be generalized to unrepresented Portuguese varieties or a different source collection.

[JSON source table](source-table.json) · [CSV source table](source-table.csv)

![Matched validation comparison](comparison.png)

[Vector figure](comparison.svg)

## One validation configuration per method

The highest observed validation configuration within each method supplies its point. Parameter variants and adaptive follow-ups are marked; they do not increase independent method counts. This presentation does not replace the campaign's frozen accuracy/speed tie policy.

| Method | Macro-F1 | Configuration | Estimated compute RTF | Selected evidence |
|---|---:|---|---:|---|
| D38 Fixed four-encoder probability fusion | 0.980483 | adaptive follow-up | 0.361201 | [D38-dev-s42-20261201T202055302422+0000](../../experiments/D38/D38-dev-s42-20261201T202055302422+0000.json) |
| D34 Speaker-grouped learned encoder stacking | 0.946484 | adaptive follow-up | 0.336941 | [D34-dev-s42-20261201T174906167833+0000](../../experiments/D34/D34-dev-s42-20261201T174906167833+0000.json) |
| D11 Whisper encoder linear probe | 0.943249 | registered/default recipe | 0.189994 | [D11-dev-s42-20261201T172532816753+0000](../../experiments/D11/D11-dev-s42-20261201T172532816753+0000.json) |
| D37 Qwen3-ASR audio-tower linear probe | 0.938519 | adaptive follow-up | 0.011515 | [D37-dev-s42-20261201T195124001838+0000](../../experiments/D37/D37-dev-s42-20261201T195124001838+0000.json) |
| D36 Speaker-balanced multi-encoder fusion | 0.906172 | adaptive follow-up | 0.349685 | [D36-dev-s42-20261201T205301721615+0000](../../experiments/D36/D36-dev-s42-20261201T205301721615+0000.json) |
| D27 Late multi-encoder fusion | 0.898640 | registered/default recipe | 0.336941 | [D27-dev-s42-20261201T174247145689+0000](../../experiments/D27/D27-dev-s42-20261201T174247145689+0000.json) |
| D09 WavLM linear probe | 0.857752 | registered/default recipe | unknown | [D09-dev-s42-20261201T172224768160+0000](../../experiments/D09/D09-dev-s42-20261201T172224768160+0000.json) |
| D32 WavLM shrinkage LDA | 0.818398 | adaptive follow-up | 0.040980 | [D32-dev-s42-20261201T174904695846+0000](../../experiments/D32/D32-dev-s42-20261201T174904695846+0000.json) |
| D23 Recognized phone n-grams | 0.812968 | registered/default recipe | unknown | [D23-dev-s42-20261201T194505128333+0000](../../experiments/D23/D23-dev-s42-20261201T194505128333+0000.json) |
| D02 MFCC RBF SVM | 0.745255 | parameter override {"C": 10} | 0.000684 | [D02-dev-s42-20261201T174904495426+0000](../../experiments/D02/D02-dev-s42-20261201T174904495426+0000.json) |
| D12 XLS-R statistical pooling | 0.673931 | registered/default recipe | 0.105967 | [D12-dev-s42-20261201T173203775649+0000](../../experiments/D12/D12-dev-s42-20261201T173203775649+0000.json) |
| D31 ECAPA speaker-representation probe | 0.669938 | registered/default recipe | 0.014430 | [D31-dev-s42-20261201T195820285935+0000](../../experiments/D31/D31-dev-s42-20261201T195820285935+0000.json) |
| D33 WavLM RBF SVM | 0.655609 | adaptive follow-up; parameter override {"C": 1} | 0.041003 | [D33-dev-s42-20261201T174905869796+0000](../../experiments/D33/D33-dev-s42-20261201T174905869796+0000.json) |
| D08 XLS-R linear probe | 0.645283 | registered/default recipe | unknown | [D08-dev-s42-20261201T171903559112+0000](../../experiments/D08/D08-dev-s42-20261201T171903559112+0000.json) |
| D10 HuBERT linear probe | 0.638148 | registered/default recipe | 0.039854 | [D10-dev-s42-20261201T172400716805+0000](../../experiments/D10/D10-dev-s42-20261201T172400716805+0000.json) |
| D29 Paired feature-perturbation consistency | 0.633531 | registered/default recipe | 0.105968 | [D29-dev-s42-20261201T174251796893+0000](../../experiments/D29/D29-dev-s42-20261201T174251796893+0000.json) |
| D25 Early acoustic-text fusion | 0.630927 | registered/default recipe | unknown | [D25-dev-s42-20261201T192749018506+0000](../../experiments/D25/D25-dev-s42-20261201T192749018506+0000.json) |
| D26 Late acoustic-text fusion | 0.630927 | registered/default recipe | unknown | [D26-dev-s42-20261201T192758640240+0000](../../experiments/D26/D26-dev-s42-20261201T192758640240+0000.json) |
| D13 Learned XLS-R layer weighting | 0.630309 | registered/default recipe | 0.112699 | [D13-dev-s42-20261201T173526992846+0000](../../experiments/D13/D13-dev-s42-20261201T173526992846+0000.json) |
| D16 Supervised contrastive projection | 0.629685 | registered/default recipe | 0.105968 | [D16-dev-s42-20261201T174232400844+0000](../../experiments/D16/D16-dev-s42-20261201T174232400844+0000.json) |
| D06 Log-mel TDNN | 0.626954 | registered/default recipe | unknown | [D06-dev-s42-20261201T171742336525+0000](../../experiments/D06/D06-dev-s42-20261201T171742336525+0000.json) |
| D30 Confidence-filtered self-training | 0.603908 | registered/default recipe | 0.105967 | [D30-dev-s42-20261201T174254954116+0000](../../experiments/D30/D30-dev-s42-20261201T174254954116+0000.json) |
| D24 Acoustic-unit n-grams | 0.557021 | registered/default recipe | 0.105515 | [D24-dev-s42-20261201T174244202141+0000](../../experiments/D24/D24-dev-s42-20261201T174244202141+0000.json) |
| D01 MFCC Gaussian mixtures | 0.554364 | registered/default recipe | unknown | [D01-dev-s42-20261201T171701854882+0000](../../experiments/D01/D01-dev-s42-20261201T171701854882+0000.json) |
| D04 Combined acoustic random forest | 0.516150 | registered/default recipe | unknown | [D04-dev-s42-20261201T171716988922+0000](../../experiments/D04/D04-dev-s42-20261201T171716988922+0000.json) |
| D07 Wav2Vec2 linear probe | 0.509222 | registered/default recipe | unknown | [D07-dev-s42-20261201T171749518662+0000](../../experiments/D07/D07-dev-s42-20261201T171749518662+0000.json) |
| D21 ASR character n-grams | 0.491750 | registered/default recipe | unknown | [D21-dev-s42-20261201T192548494768+0000](../../experiments/D21/D21-dev-s42-20261201T192548494768+0000.json) |
| D14 XLS-R temporal attention | 0.491354 | registered/default recipe | 0.105508 | [D14-dev-s42-20261201T173904369581+0000](../../experiments/D14/D14-dev-s42-20261201T173904369581+0000.json) |
| D15 XLS-R nearest prototypes | 0.454470 | registered/default recipe | 0.105969 | [D15-dev-s42-20261201T174229524810+0000](../../experiments/D15/D15-dev-s42-20261201T174229524810+0000.json) |
| D28 Train-pool graph propagation | 0.440271 | registered/default recipe | 0.105974 | [D28-dev-s42-20261201T174249601221+0000](../../experiments/D28/D28-dev-s42-20261201T174249601221+0000.json) |
| D22 ASR word n-grams | 0.433179 | registered/default recipe | unknown | [D22-dev-s42-20261201T192551090490+0000](../../experiments/D22/D22-dev-s42-20261201T192551090490+0000.json) |
| D03 Prosodic gradient boosting | 0.426217 | registered/default recipe | unknown | [D03-dev-s42-20261201T171708769462+0000](../../experiments/D03/D03-dev-s42-20261201T171708769462+0000.json) |
| D05 Log-mel CNN | 0.361072 | registered/default recipe | unknown | [D05-dev-s42-20261201T171726548393+0000](../../experiments/D05/D05-dev-s42-20261201T171726548393+0000.json) |

Confidence curves default to uncalibrated unless an explicit saved status identifies scaling. Temperature scaling is not an out-of-distribution guarantee. Cost estimates exclude decoding/loading and remain unknown when timing provenance is missing or incompatible; cached feature wall time is never deployment latency.

## All saved validation attempts

| Method | Status | Macro-F1 | Configuration | Evidence |
|---|---|---:|---|---|
| D01 | completed | 0.554364 | registered/default recipe | [D01-dev-s42-20261201T171701854882+0000](../../experiments/D01/D01-dev-s42-20261201T171701854882+0000.json) |
| D02 | completed | 0.643334 | registered/default recipe | [D02-dev-s42-20261201T171706858010+0000](../../experiments/D02/D02-dev-s42-20261201T171706858010+0000.json) |
| D02 | completed | 0.745255 | parameter override {"C": 10} | [D02-dev-s42-20261201T174904495426+0000](../../experiments/D02/D02-dev-s42-20261201T174904495426+0000.json) |
| D03 | completed | 0.426217 | registered/default recipe | [D03-dev-s42-20261201T171708769462+0000](../../experiments/D03/D03-dev-s42-20261201T171708769462+0000.json) |
| D04 | completed | 0.516150 | registered/default recipe | [D04-dev-s42-20261201T171716988922+0000](../../experiments/D04/D04-dev-s42-20261201T171716988922+0000.json) |
| D05 | completed | 0.361072 | registered/default recipe | [D05-dev-s42-20261201T171726548393+0000](../../experiments/D05/D05-dev-s42-20261201T171726548393+0000.json) |
| D06 | completed | 0.626954 | registered/default recipe | [D06-dev-s42-20261201T171742336525+0000](../../experiments/D06/D06-dev-s42-20261201T171742336525+0000.json) |
| D07 | completed | 0.509222 | registered/default recipe | [D07-dev-s42-20261201T171749518662+0000](../../experiments/D07/D07-dev-s42-20261201T171749518662+0000.json) |
| D08 | completed | 0.645283 | registered/default recipe | [D08-dev-s42-20261201T171903559112+0000](../../experiments/D08/D08-dev-s42-20261201T171903559112+0000.json) |
| D09 | completed | 0.857752 | registered/default recipe | [D09-dev-s42-20261201T172224768160+0000](../../experiments/D09/D09-dev-s42-20261201T172224768160+0000.json) |
| D09 | completed | 0.758111 | parameter override {"C": 0.01} | [D09-dev-s42-20261201T174904013778+0000](../../experiments/D09/D09-dev-s42-20261201T174904013778+0000.json) |
| D10 | completed | 0.638148 | registered/default recipe | [D10-dev-s42-20261201T172400716805+0000](../../experiments/D10/D10-dev-s42-20261201T172400716805+0000.json) |
| D11 | completed | 0.943249 | registered/default recipe | [D11-dev-s42-20261201T172532816753+0000](../../experiments/D11/D11-dev-s42-20261201T172532816753+0000.json) |
| D11 | completed | 0.910268 | checkpoint variant {"whisper": "openai/whisper-medium"} | [D11-dev-s42-20261201T210624302818+0000](../../experiments/D11/D11-dev-s42-20261201T210624302818+0000.json) |
| D11 | completed | 0.910268 | parameter override {"C": 0.1}; checkpoint variant {"whisper": "openai/whisper-medium"} | [D11-dev-s42-20261201T212320097483+0000](../../experiments/D11/D11-dev-s42-20261201T212320097483+0000.json) |
| D12 | completed | 0.673931 | registered/default recipe | [D12-dev-s42-20261201T173203775649+0000](../../experiments/D12/D12-dev-s42-20261201T173203775649+0000.json) |
| D13 | completed | 0.630309 | registered/default recipe | [D13-dev-s42-20261201T173526992846+0000](../../experiments/D13/D13-dev-s42-20261201T173526992846+0000.json) |
| D14 | completed | 0.491354 | registered/default recipe | [D14-dev-s42-20261201T173904369581+0000](../../experiments/D14/D14-dev-s42-20261201T173904369581+0000.json) |
| D15 | completed | 0.454470 | registered/default recipe | [D15-dev-s42-20261201T174229524810+0000](../../experiments/D15/D15-dev-s42-20261201T174229524810+0000.json) |
| D16 | completed | 0.629685 | registered/default recipe | [D16-dev-s42-20261201T174232400844+0000](../../experiments/D16/D16-dev-s42-20261201T174232400844+0000.json) |
| D17 | blocked_data | unmeasured | registered/default recipe | [D17-dev-s42-20261201T174235642348+0000](../../experiments/D17/D17-dev-s42-20261201T174235642348+0000.json) |
| D18 | blocked_data | unmeasured | registered/default recipe | [D18-dev-s42-20261201T174237752691+0000](../../experiments/D18/D18-dev-s42-20261201T174237752691+0000.json) |
| D19 | blocked_data | unmeasured | registered/default recipe | [D19-dev-s42-20261201T174239871806+0000](../../experiments/D19/D19-dev-s42-20261201T174239871806+0000.json) |
| D20 | blocked_data | unmeasured | registered/default recipe | [D20-dev-s42-20261201T174242037880+0000](../../experiments/D20/D20-dev-s42-20261201T174242037880+0000.json) |
| D21 | completed | 0.491750 | registered/default recipe | [D21-dev-s42-20261201T192548494768+0000](../../experiments/D21/D21-dev-s42-20261201T192548494768+0000.json) |
| D22 | completed | 0.433179 | registered/default recipe | [D22-dev-s42-20261201T192551090490+0000](../../experiments/D22/D22-dev-s42-20261201T192551090490+0000.json) |
| D23 | completed | 0.812968 | registered/default recipe | [D23-dev-s42-20261201T194505128333+0000](../../experiments/D23/D23-dev-s42-20261201T194505128333+0000.json) |
| D24 | completed | 0.557021 | registered/default recipe | [D24-dev-s42-20261201T174244202141+0000](../../experiments/D24/D24-dev-s42-20261201T174244202141+0000.json) |
| D25 | completed | 0.630927 | registered/default recipe | [D25-dev-s42-20261201T192749018506+0000](../../experiments/D25/D25-dev-s42-20261201T192749018506+0000.json) |
| D26 | completed | 0.630927 | registered/default recipe | [D26-dev-s42-20261201T192758640240+0000](../../experiments/D26/D26-dev-s42-20261201T192758640240+0000.json) |
| D27 | completed | 0.898640 | registered/default recipe | [D27-dev-s42-20261201T174247145689+0000](../../experiments/D27/D27-dev-s42-20261201T174247145689+0000.json) |
| D28 | completed | 0.440271 | registered/default recipe | [D28-dev-s42-20261201T174249601221+0000](../../experiments/D28/D28-dev-s42-20261201T174249601221+0000.json) |
| D29 | completed | 0.633531 | registered/default recipe | [D29-dev-s42-20261201T174251796893+0000](../../experiments/D29/D29-dev-s42-20261201T174251796893+0000.json) |
| D30 | completed | 0.603908 | registered/default recipe | [D30-dev-s42-20261201T174254954116+0000](../../experiments/D30/D30-dev-s42-20261201T174254954116+0000.json) |
| D31 | completed | 0.669938 | registered/default recipe | [D31-dev-s42-20261201T195820285935+0000](../../experiments/D31/D31-dev-s42-20261201T195820285935+0000.json) |
| D32 | completed | 0.818398 | adaptive follow-up | [D32-dev-s42-20261201T174904695846+0000](../../experiments/D32/D32-dev-s42-20261201T174904695846+0000.json) |
| D33 | completed | 0.655609 | adaptive follow-up; parameter override {"C": 1} | [D33-dev-s42-20261201T174905869796+0000](../../experiments/D33/D33-dev-s42-20261201T174905869796+0000.json) |
| D34 | completed | 0.946484 | adaptive follow-up | [D34-dev-s42-20261201T174906167833+0000](../../experiments/D34/D34-dev-s42-20261201T174906167833+0000.json) |
| D36 | failed | unmeasured | adaptive follow-up | [D36-dev-s42-20261201T192159749820+0000](../../experiments/D36/D36-dev-s42-20261201T192159749820+0000.json) |
| D36 | completed | 0.906172 | adaptive follow-up | [D36-dev-s42-20261201T205301721615+0000](../../experiments/D36/D36-dev-s42-20261201T205301721615+0000.json) |
| D37 | completed | 0.938519 | adaptive follow-up | [D37-dev-s42-20261201T195124001838+0000](../../experiments/D37/D37-dev-s42-20261201T195124001838+0000.json) |
| D38 | completed | 0.980483 | adaptive follow-up | [D38-dev-s42-20261201T202055302422+0000](../../experiments/D38/D38-dev-s42-20261201T202055302422+0000.json) |
