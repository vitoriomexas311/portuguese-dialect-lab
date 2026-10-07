# Campaign 001: current evidence

Generated 2026-12-01T20:41:46.356748+00:00.

Dialect detection is primary; transcription and English translation are subsequent tasks.

Completed primary configurations: **30 / 30**. Completed supplemental configurations: **8 / 8**. Attempted runs: 91.

Completion counts span separate task-specific cohorts: source-adaptation and hierarchy methods require their own audited data. They are not thirty measurements on one common task.

The score column below uses one exact matched development cohort. Consult [all matched cohort reports](COHORTS.md) for the national, regional, broad-region, hierarchy and domain comparisons.

Displayed labels: `pt-BR-interior_sp, pt-BR-minas_gerais, pt-BR-nordeste, pt-BR-rio_janeiro, pt-BR-sao_paulo`. No final-test score enters this table.

| ID | Method | Status across tasks | Comparable validation macro-F1 |
|---|---|---|---:|
| [D01](methods/D01.md) | MFCC Gaussian mixtures | completed | 0.3593 |
| [D02](methods/D02.md) | MFCC RBF SVM | completed | 0.4157 |
| [D03](methods/D03.md) | Prosodic gradient boosting | completed | 0.3452 |
| [D04](methods/D04.md) | Combined acoustic random forest | completed | 0.2481 |
| [D05](methods/D05.md) | Log-mel CNN | completed | 0.2368 |
| [D06](methods/D06.md) | Log-mel TDNN | completed | 0.3828 |
| [D07](methods/D07.md) | Wav2Vec2 linear probe | completed | 0.3403 |
| [D08](methods/D08.md) | XLS-R linear probe | completed | 0.2883 |
| [D09](methods/D09.md) | WavLM linear probe | completed | 0.3807 |
| [D10](methods/D10.md) | HuBERT linear probe | completed | 0.3562 |
| [D11](methods/D11.md) | Whisper encoder linear probe | completed | 0.3943 |
| [D12](methods/D12.md) | XLS-R statistical pooling | completed | 0.3166 |
| [D13](methods/D13.md) | Learned XLS-R layer weighting | completed | 0.2697 |
| [D14](methods/D14.md) | XLS-R temporal attention | completed | 0.3572 |
| [D15](methods/D15.md) | XLS-R nearest prototypes | completed | 0.3105 |
| [D16](methods/D16.md) | Supervised contrastive projection | completed | 0.3322 |
| [D17](methods/D17.md) | Train-source covariance alignment | completed | unmeasured |
| [D18](methods/D18.md) | Domain-adversarial bottleneck | completed | unmeasured |
| [D19](methods/D19.md) | Country to region hierarchy | completed | unmeasured |
| [D20](methods/D20.md) | Source-label group DRO | completed | unmeasured |
| [D21](methods/D21.md) | ASR character n-grams | completed | 0.1899 |
| [D22](methods/D22.md) | ASR word n-grams | completed | 0.2358 |
| [D23](methods/D23.md) | Recognized phone n-grams | completed | 0.2484 |
| [D24](methods/D24.md) | Acoustic-unit n-grams | completed | 0.1910 |
| [D25](methods/D25.md) | Early acoustic-text fusion | completed | 0.4240 |
| [D26](methods/D26.md) | Late acoustic-text fusion | completed | 0.4186 |
| [D27](methods/D27.md) | Late multi-encoder fusion | completed | 0.5148 |
| [D28](methods/D28.md) | Train-pool graph propagation | completed | 0.2021 |
| [D29](methods/D29.md) | Paired feature-perturbation consistency | completed | 0.4248 |
| [D30](methods/D30.md) | Confidence-filtered self-training | completed | 0.2923 |
| [D31](methods/D31.md) | ECAPA speaker-representation probe | completed | 0.3354 |
| [D32](methods/D32.md) | WavLM shrinkage LDA | completed | 0.3237 |
| [D33](methods/D33.md) | WavLM RBF SVM | completed | 0.2593 |
| [D34](methods/D34.md) | Speaker-grouped learned encoder stacking | completed | 0.2144 |
| [D35](methods/D35.md) | Whisper encoder LoRA detector | completed | 0.3556 |
| [D36](methods/D36.md) | Speaker-balanced multi-encoder fusion | completed | 0.5027 |
| [D37](methods/D37.md) | Qwen3-ASR audio-tower linear probe | completed | 0.3244 |
| [D38](methods/D38.md) | Fixed four-encoder probability fusion | completed | 0.4692 |

## Interpretation limits

The table does not demonstrate coverage of every Portuguese dialect. A broad pt-BR/pt-PT variety task is not a fine-grained regional dialect task. Source, speaker, demographic, topic and read-speech confounds must be considered.

Validation scores select candidates. Final-test results and group intervals must be reported separately. Uncertainty thresholds shown without a calibration record are uncalibrated. Cached extraction wall times are not end-to-end deployment latency.

Synthetic interface tests are not dialect-quality evidence. Missing or failed measurements remain explicitly unmeasured.
