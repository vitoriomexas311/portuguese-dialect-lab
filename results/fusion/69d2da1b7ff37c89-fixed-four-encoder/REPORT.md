# Adaptive fixed four-encoder diagnostic

`p = 0.75 × original D27 + 0.25 × D37`. D27 already equally averages XLS-R, WavLM and Whisper; this is an equal four-head probability vote. No weights are fitted or searched. It is a saved-validation diagnostic, not a new primary method, independently assessed result or runnable model.

Labels: `pt-BR, pt-PT`. 79 original clips and 18 supplied groups; same per-clip duration cap and training/evaluation IDs as both sources. No extra audio or per-speaker utterance aggregation.

![Fixed saved-probability comparison](comparison.png)

[SVG](comparison.svg) · [Anonymous probabilities, source hashes and complete metrics](analysis.json)

| Saved source/diagnostic | Closed-set macro-F1 |
|---|---:|
| D27 | 0.898640 |
| D37 | 0.938519 |
| fixed_four_encoder | 0.980483 |

| Comparison | Difference | Paired 95% percentile interval |
|---|---:|---|
| Fusion minus D27 | +0.081843 | [-0.006910, +0.250248] |
| Fusion minus D37 | +0.041963 | [-0.006438, +0.100953] |

Intervals resample the same whole groups within reference class for all three outcomes, with a new group ID per repeated draw to preserve multiplicity. They describe uncertainty under a small fixed read-speech cohort and support no formal superiority or SOTA claim. Confidence is uncalibrated; the closed set excludes unrepresented Portuguese varieties. No test access, source training, weight search or English/ASR result is involved.

A promising diagnostic would require a separate runnable four-encoder implementation, training/refit protocol and frozen final evaluation. No result here automatically changes model selection.

Sources:
- [D27-dev-s42-20261201T174247145689+0000](../../experiments/D27/D27-dev-s42-20261201T174247145689+0000.json)
- [D37-dev-s42-20261201T195124001838+0000](../../experiments/D37/D37-dev-s42-20261201T195124001838+0000.json)
