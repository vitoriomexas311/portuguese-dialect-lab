# Independent pre-test scientific and provenance audit

This read-only review examined public development evidence, committed selection
objects, source, and tracked-file metadata. It did not open audio, model
artifacts, private training/test indexes, or canonical test-quality files.
The [machine-readable snapshot](../../results/infrastructure/pretest-scientific-audit-001.json)
records the audited root revision, source hashes and selected evidence hashes.
No additional blocker for the planned frozen test evaluation was found.

## Task and method counts

Completed validation evidence exists for all **30 primary and 8 supplemental
method IDs**. A smoke/resource gate alone was not counted: D35 has a separate
completed development training/evaluation record. Counting only `*-dev-*`
filenames would incorrectly miss its `D35-train-*` evaluation file.

These 38 completed methods span different tasks. D17/D18/D20 need a crossed
source/domain cohort; D19 needs a three-label hierarchy. National pt-BR/pt-PT,
five Brazilian regional self-reports and two broad Brazilian labels are
separate populations and annotation meanings. The main report and cohort
index disclose this. The counts cannot be described as 38 evaluations on
30 dialects, 38 independent discoveries, or 30 supported speech communities.
Repeated seeds, C/checkpoint variants, label budgets and augmentation views
are configurations, not additional method IDs.

## Frozen primary selections and later development extensions

| Original task | Ordered finalists | Frozen validation winner |
|---|---|---|
| National | D38, D34, D11 with Whisper-small | D38 |
| Five regional self-reports | D27, D36, D38 | D27 |
| Two broad regional labels | D27, D02, D33 | D27 |

The committed original selection files preserve immutable model revisions.
Full-training/full-development label-budget and augmentation studies have
separate protocols and later choice freezes; they must not overwrite the
original selection bytes or be described as matched original screening
populations. The full-label helper validates each source recipe and selected
training/evaluation digests. Its legacy D11 compatibility rule accepts a
missing portable benchmark ID only when the original full manifest digest
matches exactly. A missing or mismatched full digest fails; an unrecorded
identity is not invented. Synthetic controls exercise these cases.

The test reporter retains the declared validation winner, groups exact
freezes/recipes/populations, and rejects conflicting repeated completed
attempts rather than choosing their highest test score. Seed variation uses
shared test examples and is labeled stability, not an independent population
replication or a new confidence interval. Natural 30-second unavailability
must remain explicitly unavailable; no padding or concatenation is justified
by a duration entry in the original recipe.

## Provenance and inference

The old medium fine-development record is marked `invalid_provenance`, with
the original completed bytes retained in the incident directory. Its genuine
558-vector extraction was accompanied by unrelated shared-log events. The
new owned-log cached replay preserves all evaluation IDs and reproduces
probabilities exactly (maximum difference **0.0**), with one medium identity,
zero feature computations and no forbidden model/audio calls. The incident
is not concealed by changing an old score or artifact.

New runner and D27 AL scopes derive events only from their owned logs, embed
public events and log hashes, and never merge into the legacy global log.
Separate calibration capture avoids mixing its events with training/test
extraction events. Frozen extractor/cache implementations remain unchanged.
Earlier D38 national probability-equivalence failure also remains separate
from the successful identical-legacy-tensor factory replay; the audit does
not claim an unproved thread/kernel cause or silently relax its tolerance.

Closed-set argmax validation ranking is preserved. Fixed-threshold deployed
metrics separately count abstentions as errors in all-reference accuracy,
recall and macro-F1, while exposing coverage and accepted-only accuracy.
This prevents high selective accuracy at tiny coverage from masquerading as
overall detection quality. The calibration temperature and threshold reuse
development speakers already involved in model selection: empirical 90%
acceptance accuracy is not a future-community guarantee. Group bootstrap
intervals condition on the chosen recipe/calibration and omit adaptive
development-selection uncertainty.

## Publication finding and minimal remedy

The targeted tracked-JSON identifier scan found **two raw Common Voice clip
IDs**, both in `results/infrastructure/qwen-encoder-probe.json` under
`selected_training_ids`. No other matches to the targeted clip-ID/128-hex
contributor patterns were found. No `.artifacts` paths or audio/model/feature
binary artifacts are tracked. This is a scoped pattern scan, not a proof of
universal anonymization; hashes of enumerable public IDs are pseudonyms.

Before broader publication, preserve the original probe bytes privately and
record their SHA-256, then replace only the public ID list with a count and
per-ID hashes plus an explicit publication-sanitation audit. Keep its
selected-training digest, model/runtime evidence and measured resource
values unchanged. Do not edit the frozen `mlx_features.py` probe implementation
or rewrite Git history as an inferred part of this correction. The coordinator
must approve the concrete public evidence edit; it was not performed here.
This finding affects publication hygiene, not test score validity.

The remaining limitations are consequential and already visible: contributor
accounts are grouping proxies, regional labels are self-reports with overlap,
read-speech/content/source cues can explain apparent accent separation,
unknown-category confidence is unreliable, development adaptation can
overfit, and unsupported worldwide targets remain unsupported. Open-source
implementation, downloadable model weights, training-data access and corpus
redistribution permissions remain separate license questions.
