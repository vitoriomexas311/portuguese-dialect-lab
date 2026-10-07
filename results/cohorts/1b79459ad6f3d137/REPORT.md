# Validation cohort 1b79459ad6f3d137

Coarse national-variety classification; this does not validate fine Portuguese dialect coverage.

Labels: `pt-BR`, `pt-PT`.

Track `primary`; duration cap 10 s; seed 42; labeled fraction 0.8.

Saved evaluation accounts: [18]; clips: [79]; training accounts: [53].

Per-label evaluation accounts from saved prediction metadata: `{"pt-BR": 12, "pt-PT": 6}`. Empty means unrecorded. Accounts are supplied contributor groups, not independently verified real-person identities.

Evaluation digest `b3fbaa6d7e91742be5f47d5ec271e957375c30637f766cb3a52014bbdc1bb2fa`; training digest `67e4ec10f8e2a61ed369c9104740877a5ae7f3513b6c248dde2ec3e8836ca395`.

Only exact labels, evaluation/training IDs, duration, fraction, seed and track are compared. Conflicting recorded portable dataset identities are additionally separated. These results cannot be generalized to unrepresented Portuguese varieties or a different source collection.

[JSON source table](source-table.json) · [CSV source table](source-table.csv)

![Matched validation comparison](comparison.png)

[Vector figure](comparison.svg)

## One validation configuration per method

The highest observed validation configuration within each method supplies its point. Parameter variants and adaptive follow-ups are marked; they do not increase independent method counts. This presentation does not replace the campaign's frozen accuracy/speed tie policy.

| Method | Macro-F1 | Configuration | Estimated compute RTF | Selected evidence |
|---|---:|---|---:|---|
| D12 XLS-R statistical pooling | 0.614978 | registered/default recipe | 0.105612 | [D12-dev-s42-20261201T200112653509+0000](../../experiments/D12/D12-dev-s42-20261201T200112653509+0000.json) |
| D20 Source-label group DRO | 0.592683 | registered/default recipe | 0.105613 | [D20-dev-s42-20261201T200419780500+0000](../../experiments/D20/D20-dev-s42-20261201T200419780500+0000.json) |
| D18 Domain-adversarial bottleneck | 0.522931 | registered/default recipe | 0.105614 | [D18-dev-s42-20261201T200416515979+0000](../../experiments/D18/D18-dev-s42-20261201T200416515979+0000.json) |
| D17 Train-source covariance alignment | 0.515368 | registered/default recipe | 0.105613 | [D17-dev-s42-20261201T200414063656+0000](../../experiments/D17/D17-dev-s42-20261201T200414063656+0000.json) |

Confidence curves default to uncalibrated unless an explicit saved status identifies scaling. Temperature scaling is not an out-of-distribution guarantee. Cost estimates exclude decoding/loading and remain unknown when timing provenance is missing or incompatible; cached feature wall time is never deployment latency.

## All saved validation attempts

| Method | Status | Macro-F1 | Configuration | Evidence |
|---|---|---:|---|---|
| D12 | completed | 0.614978 | registered/default recipe | [D12-dev-s42-20261201T200112653509+0000](../../experiments/D12/D12-dev-s42-20261201T200112653509+0000.json) |
| D17 | completed | 0.515368 | registered/default recipe | [D17-dev-s42-20261201T200414063656+0000](../../experiments/D17/D17-dev-s42-20261201T200414063656+0000.json) |
| D18 | completed | 0.522931 | registered/default recipe | [D18-dev-s42-20261201T200416515979+0000](../../experiments/D18/D18-dev-s42-20261201T200416515979+0000.json) |
| D20 | completed | 0.592683 | registered/default recipe | [D20-dev-s42-20261201T200419780500+0000](../../experiments/D20/D20-dev-s42-20261201T200419780500+0000.json) |
