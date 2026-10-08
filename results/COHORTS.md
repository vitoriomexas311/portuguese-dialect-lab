# Validation cohorts: separate tasks and fixed comparisons

Generated 2026-12-01T21:27:53.749303+00:00 from saved JSON only.

Each row is a separate task/data/sampling condition. There is no overall winner across national varieties, regional labels, source/domain challenges or hierarchical tasks. Missing/failed scores are unmeasured, never zero.

| Cohort | Track | Labels | Duration / seed | Measured methods | Saved runs |
|---|---|---|---|---:|---:|
| [1b79459ad6f3d137](cohorts/1b79459ad6f3d137/REPORT.md) | primary | pt-BR, pt-PT | 10 s / 42 | 4 | 4 |
| [37866920d3e65e11](cohorts/37866920d3e65e11/REPORT.md) | exploratory | pt-BR-interior_sp, pt-BR-minas_gerais, pt-BR-nordeste, pt-BR-rio_janeiro, pt-BR-sao_paulo | 10 s / 42 | 34 | 38 |
| [653b6e47326157bb](cohorts/653b6e47326157bb/REPORT.md) | exploratory | pt-BR-sao_paulo_state_self_report, pt-BR-south_self_report, pt-PT-unspecified | 10 s / 42 | 2 | 2 |
| [69d2da1b7ff37c89](cohorts/69d2da1b7ff37c89/REPORT.md) | primary | pt-BR, pt-PT | 10 s / 42 | 33 | 42 |
| [709f143c479d6da7](cohorts/709f143c479d6da7/REPORT.md) | primary | pt-BR-sao_paulo_state_self_report, pt-BR-south_self_report | 10 s / 42 | 9 | 9 |

## Incomplete or unassigned validation records

Records missing exact cohort identity cannot contribute a plotted score or comparison.

- [D36-dev-s42-20261201T204531912936+0000](experiments/D36/D36-dev-s42-20261201T204531912936+0000.json): timed_out; Strict cache-only attempt terminated by120s parent guard while waiting on shared model lock; no completed proof/score; original running record retained in infrastructure audit

## Frozen-test evidence kept separate

These records never choose the validation best configuration and do not enter validation figures or source tables. No cross-task or multi-seed test aggregation is performed here.

| Method | Labels | Status | Test macro-F1 | Freeze metadata | Evidence |
|---|---|---|---:|---|---|

No saved frozen-test record yet.
