# Per-method implementation reference

These pages describe actual code recipes, not claims that every configuration completed an experiment. Their linked `results/methods/Dxx.md` pages report generated live status and actual evidence. A missing/blocked run is unmeasured, not zero accuracy. Synthetic interface checks do not count as scored methods.

The reproduction commands use the CLI's common screening defaults: up to 150 training and fifty development clips per eligible label, a labeled fraction of 0.8, seed 42, ten-second audio condition and five-minute classifier fit cap. Sampling uses the recorded speaker/session-isolated manifest; all extraction/model revisions and training/evaluation digests belong with results. Commands are examples for reproducing development runs, not instructions to launch concurrent heavy jobs or access frozen test data.

| Family | References |
|---|---|
| Acoustic/supervised temporal | [D01](D01.md), [D02](D02.md), [D03](D03.md), [D04](D04.md), [D05](D05.md), [D06](D06.md) |
| Frozen speech representations | [D07](D07.md), [D08](D08.md), [D09](D09.md), [D10](D10.md), [D11](D11.md), [D12](D12.md) |
| Pooling/metric/domain objectives | [D13](D13.md), [D14](D14.md), [D15](D15.md), [D16](D16.md), [D17](D17.md), [D18](D18.md) |
| Hierarchy/robustness/lexical units | [D19](D19.md), [D20](D20.md), [D21](D21.md), [D22](D22.md), [D23](D23.md), [D24](D24.md) |
| Fusion and train-pool/consistency learning | [D25](D25.md), [D26](D26.md), [D27](D27.md), [D28](D28.md), [D29](D29.md), [D30](D30.md) |
| Supplemental/adaptive | [D31](D31.md), [D32](D32.md), [D33](D33.md), [D34](D34.md), [D35](D35.md), [D36](D36.md), [D37](D37.md), [D38](D38.md) |

D01–D30 remain the initial primary configurations. D31 is the supplemental ECAPA probe; D32–D34 are explicitly adaptive follow-ups declared after development evidence. They do not retroactively complete a blocked primary configuration. Thirty seeds or hyperparameter settings are not thirty methods.

D35 is the separately declared optional throughput-gated Whisper encoder LoRA detector. Its smoke is not a scored method result; its generic cached-head path blocks explicitly.

D36 is an adaptive training-objective comparison using equal-label/equal-speaker weighted linear heads over D27's unchanged frozen blocks and fixed equal fusion. It is separate from foundation-model family counts.

See also [shared estimator contracts and licenses](../README.md), [primary literature map](../literature-map.md), [adaptive declaration](../adaptive-followups.md), [calibration](../calibration.md), and [confound controls](../confound-controls.md).

D37 is the adaptive frozen Qwen3-ASR audio-tower probe through an independently audited community MLX runtime. It requires its own resource gate and does not establish Portuguese dialect coverage from Qwen language tokens.

D38 is the runnable adaptive fixed four-encoder equal-probability fusion. It extends the saved diagnostic with independent head refitting, strict component provenance and explicit reproduction checks; it is not a new foundation-model family.
