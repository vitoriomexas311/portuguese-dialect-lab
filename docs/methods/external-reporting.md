# Public-only reporting of the reserved external national contrast

This standalone renderer is declared before external quality is available.
It does not edit the frozen main/contrast workers, plans, artifacts or source
bindings. It reads only committed **public** result and freeze/plan/selection
JSON. It never opens source speech, private cohort/cache, trained heads,
manifests or text. No model, temperature, threshold, route or deployment
choice is fitted or selected.

## Separate comparisons and exact provenance

Require the completed `chosen-national-voxforge-result-v1` for the already
chosen D38 budget1.0 artifact and the completed
`external-primary-contrast-result-v1` containing **all three** original
primary.8 artifacts: D38, D34, D11, seed42, ten seconds. The matched table
and figures retain that predeclared method order; no score-based sorting is
performed. The budget1.0 chosen deployment receives a separate section,
figure and CSV track. Its unequal budget is not a fair method-effect contrast
and receives no cross-budget paired hypothesis test.

Validate public source paths/SHA bindings; original primary finalist/budget
selection; exact artifact/threshold/seed/duration identities; identical
primary training, calibration-DEV and canonical-test population metadata;
the fixed external source/order digest; strict four-component830-hit/zero-
computation audit; no refit/reselection flags; and complete830/92 support.
The source must retain814 clips/90 pt-BR accounts and16 clips/**two pt-PT
accounts**. Per-class account-weighted confusion row sums must be90 and2.

Closed and all-reference deployed macro-F1/accuracy/recall are checked against
the saved confusion weights. Deployment confusion retains the abstain column.
Coverage, accepted-only accuracy and accepted clip/account support are checked
separately. All-reject cases require zero coverage, zero correctness and
**null/undefined accepted-only accuracy**, not perfect selective accuracy.
When public probabilities exist, independently verify saved aggregate metrics,
accepted flags and support using those already published calibrated values.
Do not temperature-scale them a second time or choose a new cutoff.

Saved marginal CIs are validated as1000 complete label-stratified account
resamples of the same fixed policy. Missing marginal intervals remain
unmeasured. They are not subtracted to manufacture a paired interval.

## All three predeclared paired differences

Before seeing quality, declare exactly:

1. D38 minus D34;
2. D38 minus D11;
3. D34 minus D11.

For each pair report both **closed macro-F1** and **fixed-threshold all-reference
deployed macro-F1** differences: six descriptive contrasts. Positive favors
the first named method. Use1000 bootstrap draws, seed42, complete source-account
clusters stratified by the original reference label. One joint draw supplies
all methods and both scoring policies, so each pair uses identical matched
clips/clusters. A repeated account copy retains independent unit account
weight; it is not merged back into the original account's single weight.
Only the existing public probabilities, references and fixed thresholds are
used. No threshold/calibration fitting or model calls occur.

The public ordinal schema can support this: require each row0–829 exactly
once, account aliases `account-000` through `account-091`, constant reference
per account, exact per-label support and all three method probabilities.
Validate matching public row/account/reference order against the main context
when provided. A malformed or partial ordinal population fails. If the primary
public ordinal field is entirely absent, explicitly **skip** paired analysis
and display unavailability; do not invent matching or reuse marginal CIs.

Intervals are individual percentile intervals on this fixed source/account
sample. There is **no multiple-comparison correction**, familywise significance
or superiority claim, and no external-score deployment reselection. Two pt-PT
accounts, self-report labels and source shift substantially limit interpretation.

## Export and reproduction

`external_reporting.generate(main, contrast, output)` writes schema
`external-national-comparison-report-v1` in `report.json`, a readable README,
aggregate/per-label/paired CSVs, and standalone PNG/SVG figures:

- matched primary.8 F1 with saved marginal CIs, fixed-threshold
  coverage/deployment/accepted-only accuracy, and all paired F1 differences;
- per-method row-normalized deployed confusion including abstention;
- chosen D38 budget1.0 context, explicitly separate.

Source paths, result/plan/freeze/protocol/source SHA-256 identities and an opaque
ordinal-alignment digest make figures traceable without copying private IDs,
text, audio or another830-row prediction table. The source public ordinal
aliases are grouping proxies, not proof of92 unique people. Exact publisher
keys/bytes do not establish different people or absence from upstream
foundation pretraining. GPL speech remains separately licensed and private;
the repository code license does not replace source-data rights. Cached-head
timing is not frontend/deployment latency.

Only after the coordinator supplies the actual committed output files:

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m ptdialect.external_reporting \
  COMMITTED_CHOSEN_MAIN_RESULT.json COMMITTED_ALL_THREE_PRIMARY_RESULT.json \
  --output results/external-national-report/VERSION
```

Use a fresh directory; prior renders remain immutable. Source preparation uses
literal synthetic public records only. Controls check complete/matched cohorts,
budget separation, source/cache/threshold identity, missing-pairing handling,
duplicate-cluster multiplicity, exact zero differences for identical models,
reject-all semantics, accepted-account support and aggregate-only exports.
Synthetic plots are implementation checks, never actual external measurements.
