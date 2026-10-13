# Posthoc regional DEV source/reference audit

Posthoc DEV-only audit of frozen references/source joins/header/DSP and five existing machine outputs; no neural model/new normalizer/cleaning/relabel/refit/selection/test/CoVoST access.

**Disposition: unchanged full benchmark. No reference has been adjudicated wrong, and no model consensus is used as gold.**

| Regional self-report | Clips / accounts | Median reference words | Median ref words/s | Median RMS | Median quiet-frame proxy | High-agreement/reference-disagreement flags |
|---|---:|---:|---:|---:|---:|---:|
| pt-BR-interior_sp | 21 / 2 | 8.0 | 1.84 | 0.0476 | 0.184 | 0 |
| pt-BR-minas_gerais | 41 / 3 | 8.0 | 2.05 | 0.0767 | 0.206 | 1 |
| pt-BR-nordeste | 16 / 3 | 5.0 | 1.16 | 0.0536 | 0.313 | 0 |
| pt-BR-rio_janeiro | 40 / 3 | 7.0 | 1.87 | 0.0456 | 0.394 | 1 |
| pt-BR-sao_paulo | 24 / 2 | 8.5 | 1.30 | 0.0850 | 0.218 | 0 |

The machine discrepancy uses the existing frozen normalizer and symmetric word edit distance among the five outputs. The preregistered diagnostic flag requires median pairwise discrepancy≤0.2 and all five reference WER≥0.5. Agreement can reflect correlated model errors, rare words or content mismatch; it cannot prove an incorrect reference or timing boundary. No examples are published.

Audio SHA mismatches: 0. Header duration differences over 30ms: 0. Official stored WER and per-account/per-label diagnostics recompute identically. Source joins/votes, duration/RMS/fullscale/quiet proxies, anonymous account edit totals and complete source hashes are in [aggregate JSON](source-tables.json). Raw references/hypotheses/keys stay ignored and private.

Source metadata equality tests a reproducible join, not a recording’s semantic faithfulness. Volunteers’ votes are weak quality metadata, not expert dialect/reference adjudication. DSP proxies do not identify the spoken words. Sparse accounts and content/source confounds prevent attributing an outlier to accent difficulty.

Machine consensus is not gold; ambiguous clips remain unadjudicated.
Two or three account proxies per class confound any accent/content/recording explanation.
Near-fullscale and quiet frames are numerical proxies, not proven clipping or linguistic silence.
All model/reference/audio examples and individual keys stay private.
No published score or policy is changed by this audit.

Any later Portuguese-proficient human review or alternate benchmark would need a separate declared protocol and new version; these results cannot clean/relabel the current data or change frozen validation decisions.
