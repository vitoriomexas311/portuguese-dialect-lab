# Campaign 001: current evidence

Generated 2026-12-01T17:47:26.555539+00:00.

Dialect detection is primary; transcription and English translation are subsequent tasks.

Completed primary configurations: **21 / 30**. Completed supplemental configurations: **0 / 4**. Attempted runs: 25.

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
| [D10](methods/D10.md) | HuBERT linear probe | completed | 0.6381 |
| [D11](methods/D11.md) | Whisper encoder linear probe | completed | 0.9432 |
| [D12](methods/D12.md) | XLS-R statistical pooling | completed | 0.6739 |
| [D13](methods/D13.md) | Learned XLS-R layer weighting | completed | 0.6303 |
| [D14](methods/D14.md) | XLS-R temporal attention | completed | 0.4914 |
| [D15](methods/D15.md) | XLS-R nearest prototypes | completed | 0.4545 |
| [D16](methods/D16.md) | Supervised contrastive projection | completed | 0.6297 |
| [D17](methods/D17.md) | Train-source covariance alignment | blocked_data | unmeasured |
| [D18](methods/D18.md) | Domain-adversarial bottleneck | blocked_data | unmeasured |
| [D19](methods/D19.md) | Country to region hierarchy | blocked_data | unmeasured |
| [D20](methods/D20.md) | Source-label group DRO | blocked_data | unmeasured |
| [D21](methods/D21.md) | ASR character n-grams | not_run | unmeasured |
| [D22](methods/D22.md) | ASR word n-grams | not_run | unmeasured |
| [D23](methods/D23.md) | Recognized phone n-grams | not_run | unmeasured |
| [D24](methods/D24.md) | Acoustic-unit n-grams | completed | 0.5570 |
| [D25](methods/D25.md) | Early acoustic-text fusion | not_run | unmeasured |
| [D26](methods/D26.md) | Late acoustic-text fusion | not_run | unmeasured |
| [D27](methods/D27.md) | Late multi-encoder fusion | completed | 0.8986 |
| [D28](methods/D28.md) | Train-pool graph propagation | completed | 0.4403 |
| [D29](methods/D29.md) | Paired feature-perturbation consistency | completed | 0.6335 |
| [D30](methods/D30.md) | Confidence-filtered self-training | completed | 0.6039 |
| [D31](methods/D31.md) | ECAPA speaker-representation probe | not_run | unmeasured |
| [D32](methods/D32.md) | WavLM shrinkage LDA | not_run | unmeasured |
| [D33](methods/D33.md) | WavLM RBF SVM | not_run | unmeasured |
| [D34](methods/D34.md) | Speaker-grouped learned encoder stacking | not_run | unmeasured |

## Interpretation limits

The table does not demonstrate coverage of every Portuguese dialect. A broad pt-BR/pt-PT variety task is not a fine-grained regional dialect task. Source, speaker, demographic, topic and read-speech confounds must be considered.

Validation scores select candidates. Final-test results and group intervals must be reported separately. Uncertainty thresholds shown without a calibration record are uncalibrated. Cached extraction wall times are not end-to-end deployment latency.

Synthetic interface tests are not dialect-quality evidence. Missing or failed measurements remain explicitly unmeasured.
