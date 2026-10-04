# Recorded adaptations before final test access

## 2026-12-01: data coverage and compute

The first primary corpus is Common Voice 17 with 87 contributor groups for two national variety labels. This is not a 30-dialect detector benchmark. A separate five-category Brazilian regional self-report cohort has only 8–16 contributors per class and remains exploratory. Exact raw annotation strings and conservative mappings are audited separately.

Initial original-distribution VoxForge acquisition did not meet European Portuguese speaker support. Historical Common Voice use proceeded only after primary-source CC0/release/provenance review; audio stays local. Later Common Voice releases are related data, not independent external validation. Original benchmark splits remain frozen even when new sources are acquired.

Apple MPS crashed natively on an infrastructure probe. All scored experiments use CPU; feature identity records device and package versions. Actual CPU probes supported serial frozen-encoder comparisons well within the campaign budget. No paid compute was provisioned.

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
