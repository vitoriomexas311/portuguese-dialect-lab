# D27 active learning: National two-variety validation

Labels: `pt-BR, pt-PT`.

![Separate D27 learning curves](learning-curves.png)

| Policy | Mean AULC | Three-seed range | Mean final F1 |
|---|---:|---:|---:|
| committee | 0.7690 | 0.7212–0.8289 | 0.8483 |
| entropy | 0.7624 | 0.7237–0.7832 | 0.8182 |
| margin | 0.7624 | 0.7237–0.7832 | 0.8182 |
| badge | 0.7622 | 0.7232–0.8018 | 0.8579 |
| random | 0.7166 | 0.6651–0.7501 | 0.8251 |
| coreset | 0.5912 | 0.5292–0.6426 | 0.7903 |

Three-seed ranges are descriptive. The curve joins seed-mean scores at seed-mean actual audio budgets; realized budgets differ across seeds. Oracle-assisted class coverage can exceed the initial target, and whole speaker groups are indivisible. All retained queried audio is charged once, capped at ten seconds per clip. This is simulated label reveal, not newly annotated speech or evidence of statistical superiority.

These figures contain only the actual D27 detector. Earlier Whisper-linear results use a different feature representation and classifier; committee also has a different definition. They remain separate historical evidence. No sealed test scores enter these plots.

Sources: [JSON with all input hashes](summary.json).
