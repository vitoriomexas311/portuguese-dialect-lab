# Closed-set scores and fixed-threshold deployed scores

The legacy `result.metrics` remains the closed-set argmax score, with an identical `closed_set_metrics` alias. Historical validation ranking is unchanged. An independently named `deployed_metrics` reports what the stored development-selected threshold actually accepts. A run without a fixed threshold leaves deployed metrics unmeasured (`null`), not zero or an invented default cutoff.

Accept a clip when maximum probability is at least the fixed threshold. Assign a rejected clip an abstention sentinel outside the known label set. For each known reference class, rejected positives remain false negatives. Compute macro-F1 and per-class recall over **all** evaluation rows, not only accepted rows. Overall deployed accuracy gives every rejected clip zero correctness. The rectangular confusion matrix has one row per reference class and one extra prediction column named `__abstain__`, so rejected examples cannot disappear from row support.

Keep speaker weights `1 / full-evaluation clips from that speaker` fixed. Coverage is accepted weight divided by total weight. Accepted-only accuracy restricts those original weights to accepted clips and renormalizes; it is undefined when none are accepted. An all-abstain threshold such as 1.01 yields zero overall accuracy, recall and macro-F1, zero coverage and `accepted_only_accuracy=null`. It must never become a claim of perfect selective accuracy.

Macro-F1 need not decrease monotonically with rejection: abstaining on a wrong known-class prediction removes a false positive from that wrong class while retaining the false negative for the actual reference. Overall deployed accuracy cannot improve merely by rejecting predictions. Reporting both full-cohort scores and coverage makes that distinction explicit.

The runner applies the already stored development threshold after any stored temperature scaling. It records accepted flags/deployed predictions separately from unchanged probabilities. `confidence_interval` remains the closed-set interval. `deployed_confidence_interval` resamples complete speaker groups within reference-label strata using the same fixed cutoff, with a new bootstrap identity for every repeated group draw. Neither temperature nor threshold is refitted on bootstrap/evaluation labels. Intervals are conditional on the selected model/calibration/policy and do not capture all development-selection uncertainty.

Five new controls passed alongside eight existing research-invariant tests: all/partial/no abstention, invalid thresholds, fixed-cutoff intervals and duplicate-group weight preservation. Only synthetic fixtures were scored. No sealed test evidence was accessed to implement these metric definitions.

## Actual cache-hit pin preflight

[Compact audit evidence](../../results/infrastructure/cache-hit-pin-audit.json) reads one trusted locally trained **development** D27 artifact and verifies its three immutable model revisions, extractor source identity and package versions against its saved run metadata. Separately, source event 66 records 558 Whisper cache hits and zero computed rows while retaining the full model/revision/source/package identity. It demonstrates that cache-only calls still emit pin provenance; it is not asserted to be the same invocation as the selected D27 artifact.

The runner persists these identities/revision maps even on cache hits. Larger model variants still require explicit model/width overrides and restoration before inference pin validation; the audit does not authorize reusing small-model latency for another checkpoint.

D35's specialized adapter artifact has compatible matched-cohort validation fields, but its generic cached-feature factory intentionally blocks. If its eventual validation result warrants promotion, freeze a D35-specific artifact/epoch/source/duration recipe or explicitly schedule its refit before final tests. Existing seed/duration refits must not be claimed from reusing one adapter. No D35 source was changed during its running trial for this metrics/audit work.
