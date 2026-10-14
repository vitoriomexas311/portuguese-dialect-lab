# External source comparison: measured outcomes

This is an exploratory Brazil/Portugal broad-variety challenge on **830 VoxForge clips from 92 source accounts**, with 814 clips/90 pt-BR accounts and 16 clips/**only two pt-PT accounts**. It does not validate 30-dialect recognition. Source-account keys are grouping proxies, not proof of unique people.

The already chosen deployment remains D38 trained with the full labeled budget. Its result is shown separately from the matched original-finalist comparison. External results do not rank, reselect, retune or promote a deployment candidate.

[Aggregate CSV](aggregate-source.csv), [per-label CSV](per-label-source.csv), [paired CSV](paired-source.csv), [source/provenance JSON](report.json), and [QA](QA.md) bind the figures to committed measurements. No audio, private cohort/cache, trained head or manifest was opened by the renderer.

## Original finalists at the same training budget

These are the frozen original national finalists, in predeclared order. All use the same 0.8 labeled training budget, seed 42, 10-second cap, training digest, independent calibration DEV identity and canonical cohort identity. Stored temperatures and rejection thresholds are reused. No external labels fit any model, calibration or threshold.

| Method | Mechanism | Closed macro-F1 [95% account CI] | Deployed macro-F1 [95% account CI] | Account-weighted coverage | Accepted clips |
|---|---|---:|---:|---:|---:|
|D38|Equal four-head fusion: XLS-R, WavLM, Whisper small, Qwen3-ASR audio tower|0.942251 [0.892865,0.987527]|0.942251 [0.892865,0.987527]|1.000000|830/830|
|D34|Speaker-grouped OOF stacking: XLS-R, WavLM, Whisper small|0.759119 [0.710098,0.819500]|0.762328 [0.713653,0.823681]|0.995531|826/830|
|D11|Whisper small frozen encoder, linear probe|0.839255 [0.719371,0.958841]|0.838694 [0.718538,0.958555]|0.997826|828/830|

![Matched original finalists](matched-primary.png)

[Matched SVG](matched-primary.svg). Closed-set scores always choose a class. Deployed scores use each artifact's fixed threshold and retain abstentions as errors on the complete reference cohort. Coverage and accuracy use equal account weights; coverage is not the unweighted fraction of accepted clips. Accepted-only accuracy is reported separately and would be null if all clips were rejected. Removing a false positive can raise macro-F1 even while an abstention lowers all-reference accuracy; deployed F1 is not a guaranteed monotonic penalty relative to closed-set F1.

## All three predeclared paired contrasts

Paired differences use the same complete 830-row public ordinal alignment and identical 1000 label-stratified account-bootstrap draws, seed 42. Each repeated copy of a sampled account retains its own full cluster weight. Positive differences favor the first named method. These are paired intervals, not differences of marginal intervals.

| Fixed contrast | Closed macro-F1 difference [95% CI] | Deployed macro-F1 difference [95% CI] |
|---|---:|---:|
|D38−D34|+0.183132 [+0.116913,+0.244952]|+0.179923 [+0.114631,+0.241819]|
|D38−D11|+0.102996 [+0.013165,+0.194268]|+0.103557 [+0.013496,+0.194834]|
|D34−D11|-0.080137 [-0.183464,+0.039644]|-0.076366 [-0.181339,+0.042415]|

Both D38 contrasts have positive intervals in this fixed challenge; D34−D11 intervals span zero. With only two pt-PT accounts, label-stratified resampling cannot establish broad Portuguese-population precision. These descriptive percentile intervals have no multiple-comparison correction or adaptive-model-selection correction. They do not authorize external reselection or a claim of universal superiority.

## Per-label fixed-threshold behavior

![Account-weighted deployment confusion](matched-deployment-confusion.png)

[Confusion SVG](matched-deployment-confusion.svg). Rows are normalized within reference label after equal-account weighting. The abstain column remains in each row denominator. pt-PT recall is 0.916667 for D38,1.000000 for D34 and0.750000 for D11, each supported by just two source accounts; those estimates are not precise dialect-level guarantees.

## Already chosen deployment: separate full-budget context

![Separate chosen deployment](chosen-context-separate.png)

[Chosen-context SVG](chosen-context-separate.svg). This D38 artifact uses labeled fraction 1.0 and is not pooled into the matched 0.8 comparison or its paired hypotheses. A cross-budget point difference does not establish the effect of adding labels.

The chosen artifact has closed macro-F1 **0.929554** [95% account CI 0.854184,1.000000] and deployed macro-F1 **0.940719** [0.874121,0.999722]. All-reference deployed accuracy is 0.993116, account-weighted coverage 0.997826, and accepted-only accuracy 0.995280; 828 of 830 clips are accepted.

## Provenance, cost and limits

The actual chosen-model frontend run processed the complete reserved challenge before the separate strict cache-only finalist contrast. The contrast reused all 4×830 component features and did not reopen source audio, recompute frontends, refit heads, recalibrate or choose a threshold. Its 13.414-second cached-head job is not a frontend or deployment latency measurement. This reporting pass uses committed public summaries and anonymized ordinal probabilities only.

Source labels and account keys are nonexpert proxies. Exact publisher keys and file-byte isolation do not prove unique people. Foundation-model pretraining membership remains unaudited: our speaker/session/hash isolation concerns our own fitting and selection. Domain/source shift, imbalance, two pt-PT accounts and restricted broad-variety labels limit interpretation. GPL source speech remains separately licensed and private; this repository report does not relicense it.

[Attempt 1](../external-final/README.md) and its [receipt](../infrastructure/external-final-render-attempt1.json) preserve the original legend overlap. A one-line renderer-only legend relocation produced this fresh v2 directory. All three source CSVs are byte-identical and every scientific report field is unchanged except rendering metadata. Two figure versions are not two experiments, models or cohorts.
