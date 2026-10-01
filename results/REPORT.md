# Campaign 001: current evidence

Generated 2026-12-01T17:24:10.290828+00:00.

Dialect detection is primary; transcription and English translation are subsequent tasks.

Completed detector configurations: **9 / 31**. Attempted runs: 10.

| ID | Method | Status | Comparable validation macro-F1 |
|---|---|---|---:|
| [D01](methods/D01.md) | MFCC Gaussian mixtures | completed | 0.5544 |
| [D02](methods/D02.md) | MFCC RBF SVM | completed | 0.6433 |
| [D03](methods/D03.md) | Prosodic gradient boosting | completed | 0.4262 |
| [D04](methods/D04.md) | Combined acoustic random forest | completed | 0.5162 |
| [D05](methods/D05.md) | Log-mel CNN | completed | 0.3611 |
| [D06](methods/D06.md) | Log-mel TDNN | completed | 0.6270 |
| [D07](methods/D07.md) | Wav2Vec2 linear probe | completed | 0.5092 |
| [D08](methods/D08.md) | XLS-R linear probe | completed | 0.6453 |
| [D09](methods/D09.md) | WavLM linear probe | completed | 0.8578 |
| [D10](methods/D10.md) | HuBERT linear probe | running | unmeasured |
| [D11](methods/D11.md) | Whisper encoder linear probe | not_run | unmeasured |
| [D12](methods/D12.md) | XLS-R statistical pooling | not_run | unmeasured |
| [D13](methods/D13.md) | Learned XLS-R layer weighting | not_run | unmeasured |
| [D14](methods/D14.md) | XLS-R temporal attention | not_run | unmeasured |
| [D15](methods/D15.md) | XLS-R nearest prototypes | not_run | unmeasured |
| [D16](methods/D16.md) | Supervised contrastive projection | not_run | unmeasured |
| [D17](methods/D17.md) | Train-source covariance alignment | not_run | unmeasured |
| [D18](methods/D18.md) | Domain-adversarial bottleneck | not_run | unmeasured |
| [D19](methods/D19.md) | Country to region hierarchy | not_run | unmeasured |
| [D20](methods/D20.md) | Source-label group DRO | not_run | unmeasured |
| [D21](methods/D21.md) | ASR character n-grams | not_run | unmeasured |
| [D22](methods/D22.md) | ASR word n-grams | not_run | unmeasured |
| [D23](methods/D23.md) | Recognized phone n-grams | not_run | unmeasured |
| [D24](methods/D24.md) | Acoustic-unit n-grams | not_run | unmeasured |
| [D25](methods/D25.md) | Early acoustic-text fusion | not_run | unmeasured |
| [D26](methods/D26.md) | Late acoustic-text fusion | not_run | unmeasured |
| [D27](methods/D27.md) | Late multi-encoder fusion | not_run | unmeasured |
| [D28](methods/D28.md) | Train-pool graph propagation | not_run | unmeasured |
| [D29](methods/D29.md) | Paired feature-perturbation consistency | not_run | unmeasured |
| [D30](methods/D30.md) | Confidence-filtered self-training | not_run | unmeasured |
| [D31](methods/D31.md) | ECAPA speaker-representation probe | not_run | unmeasured |

## Interpretation limits

The table does not demonstrate coverage of every Portuguese dialect. A broad pt-BR/pt-PT variety task is not a fine-grained regional dialect task. Source, speaker, demographic, topic and read-speech confounds must be considered.

Validation scores select candidates. Final-test results and group intervals must be reported separately. Uncertainty thresholds shown without a calibration record are uncalibrated. Cached extraction wall times are not end-to-end deployment latency.

Synthetic interface tests are not dialect-quality evidence. Missing or failed measurements remain explicitly unmeasured.
