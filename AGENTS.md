# Research boundaries and shared contracts

This repository is independent of the Android app factory. Do not access or change app-factory repositories, RevenueCat, App Store Connect, Google Play, Firebase, or other production services. No paid compute. Use public downloadable resources or existing authorized sessions; do not request or use login codes.

Dialect detection is the primary objective. No invented dialect labels, references, measurements, or translations. Distinguish corpus accent annotations, self-report, geographic proxy, pseudo-label, and human-reviewed ground truth. Keep unsupported worldwide targets visible.

Coordinator integrates granular worker commits onto codex/research-001. Workers use isolated worktrees, write only assigned modules/docs, and never push or rewrite shared history. Scored runs use integrated code commits. Do not commit audio, models, features, secrets, or restricted transcripts. One substantial model job at a time; coordinate compute before launching it.

## Manifest contract

UTF-8 JSONL records: id, path (absolute local audio), dataset, source, recording_id, speaker_id, label, label_level, label_provenance, duration, text (nullable), english (nullable), split (train/dev/test/exploratory). Prefix speaker and recording IDs by dataset. A label must have explicit provenance. Geographic proxies are exploratory. Split speaker/session groups before chunking; no reference labels as inference features.

## Module contracts

- `ptdialect.data`: acquisition/audit CLI, canonical JSONL manifests under `.artifacts/data/`; metadata-only evidence under `results/data/`. Audio stays local. Export `load_manifest(path) -> list[dict]`.
- `ptdialect.features`: `build_features(records, name, cache_dir) -> (numpy.ndarray, list[str])`, returning rows in input order and record IDs. Cache by audio/config/model identity. Feature names documented by that module. No dialect labels used in extraction.
- `ptdialect.methods`: `METHODS` dictionary D01..D30 with name, family, feature, description; `make_estimator(method_id, n_classes, seed)` returns sklearn-style fit/predict_proba estimator. Unsupported methods fail explicitly, never silently alias a different method.
- `ptdialect.downstream`: local ASR/translation adapters and benchmark CLI. Raw reference text stays local unless redistribution is verified.
- Coordinator owns split validation, screening orchestration, active learning, reporting, tests, checkpoints, and integration.

Method status and evidence must distinguish completed, failed, timed_out, blocked_data, blocked_dependency, and not_run. A different random seed is not a different method. Hold test labels out of model selection and acquisition. Report source confounds and speaker-cluster uncertainty.
