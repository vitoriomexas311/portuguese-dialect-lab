# Validation cohort 653b6e47326157bb

Classification of the exact saved label set; domain/hierarchy claims require the corresponding recorded labels and provenance.

Labels: `pt-BR-sao_paulo_state_self_report`, `pt-BR-south_self_report`, `pt-PT-unspecified`.

Track `exploratory`; duration cap 10 s; seed 42; labeled fraction 0.8.

Saved evaluation accounts: [16]; clips: [143]; training accounts: [35].

Per-label evaluation accounts from saved prediction metadata: `{"pt-BR-sao_paulo_state_self_report": 5, "pt-BR-south_self_report": 5, "pt-PT-unspecified": 6}`. Empty means unrecorded. Accounts are supplied contributor groups, not independently verified real-person identities.

Evaluation digest `eafcc0dd8c5bb5ab7ef39d87407ea2d01f9a41b5429495dc6e40bb15c8233a85`; training digest `54e0b7851bac04f791955afad23e6b7e6064dc0c8667e6e21e271e7b504061da`.

Only exact labels, evaluation/training IDs, duration, fraction, seed and track are compared. Conflicting recorded portable dataset identities are additionally separated. These results cannot be generalized to unrepresented Portuguese varieties or a different source collection.

[JSON source table](source-table.json) · [CSV source table](source-table.csv)

![Matched validation comparison](comparison.png)

[Vector figure](comparison.svg)

## One validation configuration per method

The highest observed validation configuration within each method supplies its point. Parameter variants and adaptive follow-ups are marked; they do not increase independent method counts. This presentation does not replace the campaign's frozen accuracy/speed tie policy.

| Method | Macro-F1 | Configuration | Estimated compute RTF | Selected evidence |
|---|---:|---|---:|---|
| D19 Country to region hierarchy | 0.662555 | registered/default recipe | 0.105612 | [D19-dev-s42-20261201T200845964841+0000](../../experiments/D19/D19-dev-s42-20261201T200845964841+0000.json) |
| D12 XLS-R statistical pooling | 0.635184 | registered/default recipe | 0.105611 | [D12-dev-s42-20261201T200423015475+0000](../../experiments/D12/D12-dev-s42-20261201T200423015475+0000.json) |

Confidence curves default to uncalibrated unless an explicit saved status identifies scaling. Temperature scaling is not an out-of-distribution guarantee. Cost estimates exclude decoding/loading and remain unknown when timing provenance is missing or incompatible; cached feature wall time is never deployment latency.

## All saved validation attempts

| Method | Status | Macro-F1 | Configuration | Evidence |
|---|---|---:|---|---|
| D12 | completed | 0.635184 | registered/default recipe | [D12-dev-s42-20261201T200423015475+0000](../../experiments/D12/D12-dev-s42-20261201T200423015475+0000.json) |
| D19 | completed | 0.662555 | registered/default recipe | [D19-dev-s42-20261201T200845964841+0000](../../experiments/D19/D19-dev-s42-20261201T200845964841+0000.json) |
