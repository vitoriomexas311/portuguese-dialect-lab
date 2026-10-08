# D27 active learning: Exploratory 5-label regional validation

Labels: `pt-BR-interior_sp, pt-BR-minas_gerais, pt-BR-nordeste, pt-BR-rio_janeiro, pt-BR-sao_paulo`.

![Separate D27 learning curves](learning-curves.png)

| Policy | Mean AULC | Three-seed range | Mean final F1 |
|---|---:|---:|---:|
| entropy | 0.3035 | 0.2940–0.3133 | 0.2875 |
| coreset | 0.2993 | 0.2599–0.3715 | 0.3902 |
| random | 0.2978 | 0.1976–0.3759 | 0.3129 |
| badge | 0.2813 | 0.1872–0.3791 | 0.2910 |
| margin | 0.2378 | 0.2170–0.2781 | 0.2090 |
| committee | 0.2210 | 0.1655–0.2673 | 0.2037 |

Three-seed ranges are descriptive. The curve joins seed-mean scores at seed-mean actual audio budgets; realized budgets differ across seeds. Oracle-assisted class coverage can exceed the initial target, and whole speaker groups are indivisible. All retained queried audio is charged once, capped at ten seconds per clip. This is simulated label reveal, not newly annotated speech or evidence of statistical superiority.

These figures contain only the actual D27 detector. Earlier Whisper-linear results use a different feature representation and classifier; committee also has a different definition. They remain separate historical evidence. No sealed test scores enter these plots.

Sources: [JSON with all input hashes](summary.json).
