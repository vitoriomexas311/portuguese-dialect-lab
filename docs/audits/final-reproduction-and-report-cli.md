# Final report CLI and completion metadata audit

This is a model-free audit, not a test-quality report. The source was verified at `8817ed7`; the attached live checkpoint snapshot can become stale while the coordinator is still executing frozen jobs. No canonical experiment JSON, test quality, prediction, audio, model artifact or manifest was opened for this status check.

## Reproduction result

The separate clean checkout and newly created core environment matched all65 locked packages and passed all300 controls. See [exact evidence](../../results/infrastructure/clean-core-reproduction-8817ed7.json). The earlier watchdog failure remains preserved; no passing result overwrites it.

## CLI review

`python -m ptdialect.final_detector_report --help` succeeded using the isolated editable environment and exposes `--selections` (required), `--plans`, `--checkpoints` and `--output`. Do not execute the real reporting command until canonical result/selection/checkpoint bytes are committed. The generator skips uncommitted canonical results and records those paths explicitly; supplied selections/plans/checkpoints must match HEAD. It does not open audio, model artifacts, source manifests or generate predictions.

The concrete final command from repository root is:

```sh
PYTHONPATH=src .venv/bin/python -m ptdialect.final_detector_report \
  --selections results/selections/*-primary.v1.json \
    results/full-label/*/deployment-test-budget-*.json \
    results/augmentation/*/final-deployment-test.json \
  --plans results/full-label/*/plan.json results/augmentation/*/plan.json \
  --checkpoints results/checkpoints/finalists-*.json \
  --output results/final-detectors
```

This command is documented, not executed in this audit. It includes original finalists, both label budgets and the final data-choice freeze without selecting from test scores. Checkpoint SHA matching keeps unrelated files from redefining another freeze. The reporter validates saved payloads, retains frozen winners, rejects conflicting repeated completions, and labels missing/deployed-null values rather than inventing zeros.

## Live process-status matrix

The matrix below reads checkpoint status only. `finished` means the runner process exited successfully; canonical payload/quality validation is deliberately outside this audit. An initial wrong minimum-duration skip for national10s was corrected before national quality access. Current short-cap code retries it and preserves superseded history; do not publish that stale skip as final unavailability. Thirty-second unavailability needs its own explicit committed reason, not an inference from missing jobs.

| Freeze | Cap | Expected cells | Process metadata | Operational interpretation |
|---|---:|---:|---|---|
| `results/selections/broad2-primary.v1.json` | 3s | 9 | not_recorded_yet: 9 | pending_or_incomplete_metadata_snapshot |
| `results/selections/broad2-primary.v1.json` | 10s | 9 | finished: 9 | process_grid_finished_quality_uninspected |
| `results/selections/broad2-primary.v1.json` | 30s | 9 | not_recorded_yet: 9 | pending_or_incomplete_metadata_snapshot |
| `results/selections/fine5-primary.v1.json` | 3s | 9 | not_recorded_yet: 9 | pending_or_incomplete_metadata_snapshot |
| `results/selections/fine5-primary.v1.json` | 10s | 9 | finished: 9 | process_grid_finished_quality_uninspected |
| `results/selections/fine5-primary.v1.json` | 30s | 9 | not_recorded_yet: 9 | pending_or_incomplete_metadata_snapshot |
| `results/selections/national-primary.v1.json` | 3s | 9 | not_recorded_yet: 9 | pending_or_incomplete_metadata_snapshot |
| `results/selections/national-primary.v1.json` | 10s | 9 | not_recorded_yet: 9 | retry_pending_superseded_exact_length_skip |
| `results/selections/national-primary.v1.json` | 30s | 9 | not_recorded_yet: 9 | pending_or_incomplete_metadata_snapshot |
| `results/full-label/933fc651b696419b/deployment-test-budget-0.8.json` | 3s | 3 | not_recorded_yet: 3 | pending_or_incomplete_metadata_snapshot |
| `results/full-label/933fc651b696419b/deployment-test-budget-0.8.json` | 10s | 3 | finished: 3 | process_grid_finished_quality_uninspected |
| `results/full-label/933fc651b696419b/deployment-test-budget-1.0.json` | 3s | 3 | not_recorded_yet: 3 | pending_or_incomplete_metadata_snapshot |
| `results/full-label/933fc651b696419b/deployment-test-budget-1.0.json` | 10s | 3 | finished: 3 | process_grid_finished_quality_uninspected |
| `results/full-label/9406cfd17fffa63f/deployment-test-budget-0.8.json` | 3s | 3 | not_recorded_yet: 3 | pending_or_incomplete_metadata_snapshot |
| `results/full-label/9406cfd17fffa63f/deployment-test-budget-0.8.json` | 10s | 3 | finished: 3 | process_grid_finished_quality_uninspected |
| `results/full-label/9406cfd17fffa63f/deployment-test-budget-1.0.json` | 3s | 3 | not_recorded_yet: 3 | pending_or_incomplete_metadata_snapshot |
| `results/full-label/9406cfd17fffa63f/deployment-test-budget-1.0.json` | 10s | 3 | finished: 3 | process_grid_finished_quality_uninspected |
| `results/full-label/d1ce61daf2303fc5/deployment-test-budget-0.8.json` | 3s | 3 | not_recorded_yet: 3 | pending_or_incomplete_metadata_snapshot |
| `results/full-label/d1ce61daf2303fc5/deployment-test-budget-0.8.json` | 10s | 3 | not_recorded_yet: 3 | retry_pending_superseded_exact_length_skip |
| `results/full-label/d1ce61daf2303fc5/deployment-test-budget-1.0.json` | 3s | 3 | not_recorded_yet: 3 | pending_or_incomplete_metadata_snapshot |
| `results/full-label/d1ce61daf2303fc5/deployment-test-budget-1.0.json` | 10s | 3 | not_recorded_yet: 3 | retry_pending_superseded_exact_length_skip |
| `results/augmentation/9406cfd17fffa63f/final-deployment-test.json` | 3s | 3 | not_recorded_yet: 3 | pending_or_incomplete_metadata_snapshot |
| `results/augmentation/9406cfd17fffa63f/final-deployment-test.json` | 10s | 3 | finished: 3 | process_grid_finished_quality_uninspected |

[Source-hashed metadata snapshot](../../results/infrastructure/final-detector-completion-metadata-8817ed7.json) records every method/seed cell. This is not the final completion verdict; regenerate status after coordinator execution and commits finish.

## Scientific scope

Upstream foundation pretraining membership remains unaudited. Our speaker/session/hash isolation applies to benchmark splits and local head/adaptation training only; it does not prove that a pretrained speech/text model never encountered these recordings, contributors, prompts or related corpora. Closed-set ranking, fixed-threshold deployed scores, conditional group intervals and shared-test seed stability must remain separately labeled.
