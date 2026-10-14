# Portuguese Dialect Lab: research handoff

Portuguese dialect detection comes first, followed by Portuguese transcription and English translation. The repository contains an audited thirty-target research inventory and measured detector/active-learning experiments. It does not establish recognition of every Portuguese dialect.

Exact-target data coverage remains **0 primary-supported, 4 exploratory and 26 unsupported**. Country identification, broad regional categories and fine regional targets are separate tasks. Unknown or unacquired speakers are not measured zeros.

## Final evaluation status

Final results below come from committed aggregate evidence. A successful download, resource gate, implementation control or DEV selection does not complete a final quality evaluation.

| Evaluation | Included status | Evidence |
|---|---|---|
| Frozen detector tests | completed | [aggregate report](selected-detectors/README.md) |
| Reserved VoxForge external challenge | completed | [aggregate report](external-final.v2/README.md) |
| Portuguese ASR and dialect conditioning | completed | [aggregate report](asr-final/README.md) |
| English translation with independent references | completed | [aggregate report](english-final/README.md) |

**Frozen detector tests:** The development-selected country detector reaches account-balanced test macro-F1 0.898 (95% interval 0.781–0.978). Fine-region and broad-region closed-set F1 are 0.464 and 0.575; both fixed regional deployment policies abstain on every test clip. All 96 frozen test fits completed. These results do not establish recognition of all 30 Portuguese dialect targets or accuracy on 30 seconds of audio.

**Reserved VoxForge external challenge:** The chosen full-budget D38 detector completed all 830 reserved VoxForge clips/92 source accounts: closed macro-F1 0.92955 (95% account interval 0.85418–1.00000), deployed F1 0.94072, coverage 0.99783. Only two accounts are pt-PT. A separate strict cached comparison of all three original finalists at the same 0.8 budget scored D38 0.94225, D34 0.75912 and D11 0.83926; both predeclared D38 paired F1 intervals are positive on this cohort. No refit, recalibration or external model promotion occurred. The full-budget context is not pooled with the matched-budget contrast.

**Portuguese ASR and dialect conditioning:** Five open-model ASR candidates were measured on both DEV cohorts, followed by actual dialect-prompt controls and frozen-policy held-out comparisons. National predicted routing worsened account/label-macro normalized WER to 0.08463 versus global Whisper large-v3 0.05420 on 195 clips/18 accounts; paired difference +0.03043 (95% interval +0.00487 to +0.06432). The fine-region generic Parakeet policy scored 0.11991 on 98 clips/13 accounts. No test-driven policy switch was made.

**English translation with independent references:** All three predeclared candidates completed the same 100-clip human-reference English test. DEV-selected OPUS scored chrF++ 69.43 (95% account-bootstrap interval 65.25–73.21) and BLEU 50.38. Direct Whisper scored 71.33/52.95; Qwen scored 67.85/44.51. Both primary chrF++ paired intervals against OPUS include zero; the secondary OPUS-versus-Qwen BLEU interval is positive. All 300 translations were retained with zero empty outputs. No test-based selection change was made.

These statuses describe evidence included here, not live process state. No missing result is zero accuracy, and no final winner is selected from test results.

## What actually completed: units and dated counts

The committed [record inventory](checkpoints/research-evidence-inventory.json) was assembled from source commit `e5f7309a1211d0ef3cd6be6d8b37e650ee969619`. Its counts are a dated snapshot, not an automatic census of current or running jobs.

- **30 primary configurations D01–D30 and 8 supplemental configurations D31–D38** have completed evidence on their declared tasks. These are configurations across shared method families, not 38 independent foundation models or 38 complete thirty-dialect systems.
- **72 active-learning records**, with statuses `{"completed": 72}`, represent four separate 18-run studies (two representations/detectors × two cohorts × six strategies × three seeds). They are simulated label reveals, not 72 new detector methods or live human annotation.
- **193 experiment records** have snapshot statuses `{"blocked_data": 4, "completed": 185, "failed": 1, "invalid_provenance": 1, "smoke_passed": 1, "timed_out": 1}`. Repeated seeds, budgets, checkpoints, smoke results, provenance-invalid attempts and shared test populations do not create independent methods/replications.
- The separate matched label-budget/data-extension report contains **21 actual DEV runs** (18 budget comparisons plus 3 training-append runs). These do not add method IDs.

Historical failures remain visible even after a configuration later succeeds. Blocked data and unvalidated source alignment are distinct from failed model quality. Use the linked detector aggregate for exact completed, missing, failed and unavailable test-cell counts.

## Data scope and worldwide gaps

[Worldwide coverage figures and source tables](coverage/README.md) distinguish the exact-target inventory from four related benchmark tasks. No broad parent label proves its city/region descendants, and overlapping CV17/CV22 contributor pools must not be added.

![Thirty-target data inventory](coverage/worldwide-inventory.png)

The primary eligibility rule remains at least 20 supplied independent-group proxies per label, five development and five test groups, ten usable capped minutes and verified provenance/rights. Contributor accounts are not verified unique people. The five-label fine task is exploratory and has only 13 DEV accounts; a high national-variety score cannot repair that evidence gap.

All eight African/Asian overseas targets remain unsupported by a qualifying acquired benchmark. Published interviews, media entries and text profiles are not interchangeable with usable, licensed, independently grouped speech. Portuguese-based creoles and generic learner accents cannot fill missing Portuguese community labels. The CORDIAL pilot produced only two unvalidated candidate spans and no central-southern candidates; it creates no primary dialect dataset.

## Retained negative and diagnostic evidence

- LoRA adaptation lowered matched fine-region DEV quality under the bounded tested recipe; this does not establish that all fine-tuning fails.
- Regional active-learning gains were absent or small and unstable across the declared studies. Binary entropy/margin rankings can coincide; they are not independent confirmations.
- Withheld-category diagnostics show that confident closed-set decisions can accept an unseen regional category. Distance scores did not establish universal unknown-dialect rejection.
- More labels did not consistently improve DEV scores. The small TRAIN append improved all three matched 1.0-label controls yet did not beat the retained original 0.8 fine recipe. Changed fullDEV populations must not be compared causally with capped screening scores.
- Source, lexical, speaker, recording-channel and read-speech effects remain plausible. Reference-text controls are oracle diagnostics and are not deployable detectors. Corpus licenses and model-weight licenses remain separate.

## Reading paths

### Campaign and detector methods

Start with the declared goal, then inspect each recipe and the primary literature. Completion spans distinct tasks and methodological families.

- [Twelve-hour preregistration and scientific gates](../docs/CAMPAIGN.md)
- [Campaign closeout, actual duration and remaining objective](../docs/CAMPAIGN_CLOSEOUT.md)
- [Thirty primary configurations and eight adaptive additions](../docs/methods/README.md)
- [All D01–D38 recipe pages](../docs/methods/registry/README.md)
- [Method-to-literature map](../docs/methods/literature-map.md)
- [Matched development cohort reports](COHORTS.md)
- [Adaptive schedule and implementation decisions](../docs/ADAPTATIONS.md)
- [Selected canonical detector test results](selected-detectors/README.md)
- [All frozen test figures by task and label budget](final-detectors/INDEX.md)
- [Reserved external source transfer and all matched finalists](external-final.v2/README.md)

### Data, taxonomy and worldwide coverage

Inspect actual source annotations, grouping, rights and missing communities before interpreting any model score.

- [Thirty-target hierarchy and distinctions](../docs/taxonomy/INVENTORY.md)
- [Worldwide coverage figures and aggregate matrices](coverage/README.md)
- [Primary source and dataset audit](../docs/data/SOURCE_AUDIT.md)
- [Historical Common Voice CC0 basis](../docs/data/COMMON_VOICE_HISTORICAL_BASIS.md)
- [Cross-cohort overlap and dependence](../docs/data/OVERLAP.md)
- [African and Asian Portuguese source leads](../docs/data/OVERSEAS_COVERAGE.md)
- [CORDIAL alignment route and actual unvalidated pilot](../docs/data/CORDIAL_PILOT.md)

### Active learning and training-data efficiency

Read both positive and negative retrospective label-reveal simulations. Durations and account counts are proxies, not human annotation costs.

- [Original national Whisper-linear simulation](active/SUMMARY.md)
- [Negative five-region Whisper-linear simulation](active/70f80f1e17e5-whisper/REPORT.md)
- [D27 actual national and regional learning curves](active/d27-summary/README.md)
- [All 21 matched DEV label-budget/data-extension runs](development-growth/README.md)
- [TRAIN-only augmentation protocol](../docs/methods/augmentation-comparison-protocol.md)

### Adaptation, domains and diagnostic failures

Source adaptation, hierarchical prediction and encoder tuning answer different questions from an ordinary regional closed-set task.

- [Actual LoRA adaptation and negative regional result](experiments/D35/README.md)
- [Genuine mixed-source training cohort](../docs/data/DOMAIN_COHORT.md)
- [Mixed-resolution hierarchy limitations](../docs/data/HIERARCHICAL_COHORT.md)
- [Nuisance and oracle-reference-text controls](controls-regional/README.md)
- [Fixed-winner reliability, risk/coverage and contributor errors](calibration-errors/README.md)
- [Unseen-category max-confidence diagnostic](open-set/README.md)
- [Train-distance novelty follow-up](distance-novelty/README.md)
- [Qualified latency and cost interpretation](../docs/methods/latency.md)
- [Feature provenance incident retained transparently](infrastructure/feature-provenance-incident-001/README.md)

### Transcription, dialect conditioning and English evaluation

Read actual generic ASR, frozen-policy held-out results and the complete human-reference English comparison. Functional long-audio coverage is separate from reference-backed accuracy.

- [Actual held-out Portuguese ASR and negative routing result](asr-final/README.md)
- [Three actual English candidates on DEV50 and TEST100](english-final/README.md)
- [Verified experimental end-to-end policy and commands](../docs/downstream/composite-pipeline.md)
- [Actual continuous 65-second functional coverage](functional-pipeline/README.md)
- [Five actual generic ASR candidates on both DEV cohorts](asr-development/README.md)
- [Small-account ASR outlier and source-reference audit](data/regional-reference-audit/DIAGNOSIS.md)
- [Downstream benchmark and conditions](../docs/downstream/benchmark.md)
- [Native ASR quality campaign](../docs/downstream/native-quality-queue.md)
- [Experimental selected ASR/MT runtime identities](../docs/downstream/selected-experimental-runtimes.md)
- [Generic, predicted and oracle dialect routing](../docs/downstream/routing-study.md)
- [English reference and sealed-evaluation policy](../docs/downstream/sealed-english-evaluation.md)
- [Reserved external source challenge protocol](../docs/methods/voxforge-external-protocol.md)
- [Exact serial execution, conditioning and sealed-test commands](../docs/downstream/execution-cookbook.md)

### Reproduce, inspect and extend

Reproduction retains exact data/checkpoint/source identities and failures. Implementation controls alone never count as dialect accuracy.

- [Environment, data and experiment reproduction](../docs/REPRODUCE.md)
- [Model-weight and dependency license audit](../docs/models/license-audit.md)
- [Canonical detector report protocol](../docs/methods/final-detector-report-protocol.md)
- [Assembler and outcome inclusion contract](../docs/reporting/USER_REPORT.md)
- [Retained infrastructure, data and publication audits](../docs/audits/README.md)
- [Exact completion units and copied-evidence treatment](../docs/reporting/COMPLETION_LEDGER.md)
- [Fresh offline installation and 427 implementation controls](infrastructure/clean-core-reproduction-final.json)
- [Homogeneous completion/failure ledger and source records](completion-ledger/README.md)

## Reproducibility and report boundaries

Every scored experiment retains its source/configuration, data identity and status. Models, source audio, restricted transcripts, reference translations and feature arrays stay outside Git. Source and weight rights are audited separately; research-restricted corpus permission does not become a permissive deployment license.

This assembler reads only three whitelisted committed aggregate JSON inputs, its navigation config and optional explicitly approved aggregate outcome reports. It never scans raw experiment JSONs, opens audio/model artifacts, scores examples, refits/calibrates, reranks candidates or updates selection freezes. Local link validation checks tracked paths without loading linked research contents.

Regenerate this report from its committed inputs:

```sh
.venv/bin/python -m ptdialect.user_report --include-final-outcomes --outcomes configs/final-report-sections.json
```

Final outcome inclusion requires a committed coordinator-curated section manifest plus `--include-final-outcomes --outcomes PATH`; see [assembler protocol](../docs/reporting/USER_REPORT.md). The opt-in is a workflow guard, not an assertion that a report is scientifically correct or that authorization exists independently of the coordinator.
