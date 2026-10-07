# Recorded adaptations before final test access

## 2026-12-01: data coverage and compute

The first primary corpus is Common Voice 17 with 87 contributor groups for two national variety labels. This is not a 30-dialect detector benchmark. A separate five-category Brazilian regional self-report cohort has only 8–16 contributors per class and remains exploratory. Exact raw annotation strings and conservative mappings are audited separately.

Initial original-distribution VoxForge acquisition did not meet European Portuguese speaker support. Historical Common Voice use proceeded only after primary-source CC0/release/provenance review; audio stays local. Later Common Voice releases are related data, not independent external validation. Original benchmark splits remain frozen even when new sources are acquired.

Apple MPS crashed natively on an infrastructure probe. Initial scored experiments used CPU; feature identity records device and package versions. Actual CPU probes supported serial frozen-encoder comparisons well within the campaign budget. Later native/MLX allocations are recorded separately below. No paid compute was provisioned.

## Configuration distinctions

The implementation includes a log-mel TDNN as D06. The originally considered ECAPA speaker-representation probe is retained separately as supplemental D31. D01–D30 remain the primary registry; no seed or scalar hyperparameter change counts as a separate method.

After D09's strong preliminary validation performance, supplemental followups D32 (WavLM shrinkage LDA), D33 (WavLM nonlinear SVM), and D34 (speaker-grouped out-of-fold learned multi-encoder fusion) were requested before those experiments ran. These are adaptive research choices, not part of the original preregistration. They must not be presented as independent confirmation of the hypothesis that selected them.

## Label-budget realism

Active learning queries entire supplied speaker groups. An already-labeled speaker's other clips are not counted as requiring a new independent dialect label. Budgets charge retained audio duration and are approximate because speaker groups are indivisible; plot actual budgets. The initial seed deliberately contains every label and is explicitly oracle-assisted.

## Calibration and deployment

Screening scores are closed-set classification results; abstention curves do not make uncalibrated probabilities calibrated. Final detector artifacts fit a scalar temperature on development speakers and select an empirical development acceptance threshold. Reusing development speakers for those two steps is disclosed; neither guarantees accuracy under distribution shift. Test labels never fit calibration or thresholds.

The inference command requires pinned encoder/hypothesis identities by default, processes the full audio for ASR in bounded chunks, and uses dialect-conditioned ASR only when a validated policy and evidence are present. A working end-to-end demo is separate from evidence that dialect conditioning improves transcription.

## 19:06 UTC: duration evidence and regional acquisition

None of the frozen national, five-category regional or CV22 broad-regional
benchmarks contains a natural clip of at least 30 seconds. Their maximum clip
lengths are 10.440, 10.476 and 11.124 seconds respectively. Finalists retain
3-second and up-to-10-second conditions. The planned 30-second condition is
unavailable; padding, joining unrelated read clips or variable-budget
speaker-level aggregation cannot establish continuous 30-second performance.

The five-category active-learning simulation completed all 18 strategy/seed
runs. Random acquisition has the highest mean normalized learning-curve area
in this cohort; no regional active-learning improvement is claimed. Initial
oracle-assisted class coverage uses 9.8–21.9% of pool audio across seeds, rather
than a uniform 10%, because supplied speaker groups are indivisible. Within
each seed all strategies share the same initial labels. See the
[cohort-specific curves and budget disclosure](../results/active/70f80f1e17e5-whisper/REPORT.md).

## 20:48 UTC: follow-ups, runtime and metric distinctions

All thirty primary configurations now have a measured development outcome on
an appropriate audited task. Domain objectives require crossed source/label
training cells; the hierarchy uses a separate mixed-resolution population.
These are thirty configurations across tasks, rather than thirty methods all
evaluated on one common regional cohort. Eight supplemental configurations
D31–D38 are tracked separately. Hyperparameter/checkpoint changes add no method.

Actual guarded Qwen audio-encoder extraction runs used the isolated MLX Metal
environment. Three older encoder components remain CPU, so the D38 four-head
fusion has mixed, explicitly recorded runtime provenance. Its identical-input
replay reproduces the prescribed vote; the initial national strict numerical
mismatch remains a failure of that comparison. Newly extracted training vectors
differ by roughly 1e-6 and the fitted probabilities by up to .00633. No argmax
changed. The underlying thread/kernel cause was not established. See the
[complete audit](../results/infrastructure/d38-refit-audit/README.md).

After the original screen, a passed training-only resource gate justified a
serial Whisper-medium checkpoint comparison on the same fine and national
development cohorts. This extends the detection phase with one-hour per-job
watchdogs rather than starting a test or claiming a new model family. The
separate full-label and TRAIN-only augmentation comparisons were specified
before their outcomes. All adaptive choices must finish before any real
detector test record is created.

The original primary-metric intention penalizes abstention. Implementation
screening used closed-set argmax macro-F1 for ranking; that historical selection
rule is retained and disclosed. Final reporting will present both the
closed-set score and the separate deployed-policy score/coverage, with every
rejection counted as incorrect for overall accuracy and a false negative for
its reference class. A high accuracy among a small accepted subset cannot be
presented as overall recognition accuracy. See the
[explicit metric definitions](methods/deployed-metrics.md).
