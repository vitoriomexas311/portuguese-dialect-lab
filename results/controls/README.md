# Matched development confound controls

Measured 2026-12-01 using integrated code commit `5936d884157682f7ded319b6d82cbd6e46b412b3`. [Machine-readable evidence](confound-controls-s42-20261201T172401274225+0000.json) records all settings and metrics. The primary manifest, labeled training and development evaluation digests exactly match `D02-dev-s42-20261201T171706858010+0000`.

The cohort contains 236 labeled training clips from 41 anonymous contributor accounts and 79 held-out development clips from 18 accounts, across pt-BR/pt-PT self-reported national varieties. Models fit training data only; all scores below are speaker-weighted development scores. No test audio was opened or test score computed. This is a single-source benchmark, and account counts do not independently verify real-world speaker identity.

| Diagnostic | Macro-F1 | Accuracy | Balanced accuracy |
|---|---:|---:|---:|
| Training-prior majority | 0.400 | 0.667 | 0.500 |
| Stratified random, seed 42 | 0.488 | 0.510 | 0.495 |
| Constant probabilistic prior | 0.400 | 0.667 | 0.500 |
| Header nuisance classifier | 0.301 | 0.324 | 0.297 |
| Headers plus lightweight signal summaries | 0.546 | 0.658 | 0.554 |
| **ORACLE reference-transcript classifier** | 0.488 | 0.551 | 0.489 |

For context, the matched D02 MFCC/RBF-SVM detector's development macro-F1 is 0.643. Its higher point estimate than these controls is descriptive; no paired significance test or uncertainty interval for the difference was computed here. These six diagnostics do not count toward thirty tested detector configurations.

The random-label control's mean macro-F1 over twenty RNG seeds is 0.486, with standard deviation 0.085. This measures randomization on the same fixed clips, not uncertainty over a new set of speakers. The speaker-weighted training prior is 0.659 pt-BR / 0.341 pt-PT. Development has twelve pt-BR and six pt-PT accounts, explaining why majority prediction reaches 0.667 accuracy while macro-F1 is only 0.400.

One of 79 development references exactly overlaps a training reference after Unicode/case/whitespace normalization, or 1.27%. Reference texts are not exported. The oracle text baseline shows no strong class separation in this particular small train/dev setting. This does not rule out lexical, topic or style confounds for another classifier or cohort; it also does not license using reference transcripts as inference features.

Adding simple signal summaries produces mild label predictability relative to the header-only model. Energy and zero-crossing statistics can reflect both recording conditions and legitimate speech properties. This does not prove that D02 or any speech encoder exploits a shortcut, and the poor header-only result cannot demonstrate that all collection confounds are absent. More independent sources and prompt/recording-condition challenge sets remain useful follow-up work.

The complete lightweight diagnostic run took approximately 0.92 seconds in its recorded environment, excluding Python startup. This timing is not speech-detector deployment latency. See [control definitions and limitations](../../docs/methods/confound-controls.md).
