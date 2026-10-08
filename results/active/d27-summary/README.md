# Actual D27 active-learning follow-up

The genuine D27 detector completed **36 simulated label-reveal runs**: six
strategies × seeds 17/42/73 on each of two separate development cohorts.
These are 36 policy/seed configurations of one existing detector, not 36 new
methods, and no sealed test audio was used.

| Task | Best mean AULC | Random mean AULC | Main observation |
|---|---:|---:|---|
| [National pt-BR/pt-PT](ea2045fc66ba/README.md) | Committee 0.7690 | 0.7166 | Uncertainty/committee policies improve the descriptive mean over random; absolute D27 curves are lower than earlier Whisper-linear curves. |
| [Exploratory five regional labels](70f80f1e17e5/README.md) | Entropy 0.3035 | 0.2978 | The 0.0057 mean difference is small, with three-seed ranges overlapping heavily. This does not establish a useful annotation advantage. |

National entropy and margin produce identical binary rankings and both have
mean AULC 0.7624. They are distinct formulas, not two independent discoveries.
Their regional results differ because there are five classes. National
core-set is a negative result (0.5912); regional committee is also weak
(0.2210). There is no consistently best acquisition policy across tasks.

The three-seed ranges in each figure are descriptive ranges, not confidence
intervals or a significance test. Realized labeled-audio budgets differ among
seeds because whole speaker groups are indivisible. The initial class-balanced
seed uses an oracle and can exceed its nominal ten-percent budget. AULC uses
each run's realized budget span; it is not an exact common-budget comparison
across seeds. The evaluation unit remains speaker-balanced utterance F1.

The national cohort has 300 candidate clips from 51 accounts and 79 held-out
dev clips from 18 accounts. The regional cohort has 416 candidate clips from
36 accounts and 142 held-out dev clips from 13 accounts. These are related
read-speech tasks with corpus/self-report and demographic/content confounds,
not evidence of complete worldwide Portuguese dialect coverage or live human
annotation. Prior Whisper-linear results remain unchanged and separately
documented: classifier/representation, and committee definition, differ.
Model selection success at an 80%-labeled static screen does not guarantee
success with a much smaller revealed seed.

Both external guards passed: national 13.019 seconds and 582,221,824 sampled
peak RSS bytes; regional 25.925 seconds and 677,363,712 bytes, below the
600-second/10-GiB limits. All feature rows were already cached: each of three
encoders had 379 national or 558 regional hits and zero computations. All
audio/model/MLX worker denial counters stayed zero. Three read-only model-lock
bypasses were scoped inside the denial guards. The owned event logs were not
merged into the global log, so concurrent medium-model extraction provenance
was preserved.

The controller verified each policy's initial seed digest against the legacy
study and checked exact labels, evaluation digest, candidate-training digest,
audio pool, committed model pins and feature-source hash. Source/runtime
identity and all three fitting-package versions are embedded in each run.
No hyperparameter or acquisition-weight search followed these outcomes.

Evidence: [national external guard](../../../infrastructure/active-d27-national.json),
[regional external guard](../../../infrastructure/active-d27-fine.json),
[source-hashed report index](index.json), and the
[declared protocol](../../../../docs/methods/active-d27.md).
