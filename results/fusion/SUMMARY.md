# Fixed four-encoder vote: adaptive validation diagnostic

The one declared formula was `0.75 × original D27 + 0.25 × D37`, equivalent to equal probability votes from XLS-R, WavLM, Whisper and Qwen heads. No other weight or subset was tried. This reads saved predictions only: no model, audio, training, new method count or sealed-test evaluation.

| Separate task | Original D27 | Qwen D37 | Fixed four-head vote | Interpretation |
|---|---:|---:|---:|---|
| Two national varieties; 79 clips / 18 groups | 0.898640 | 0.938519 | 0.980483 | Promising adaptive point; paired intervals remain wide |
| Five Brazilian regional self-reports; 142 clips / 13 groups | 0.514838 | 0.324384 | 0.469171 | Negative result relative to the original regional fusion |

All values are closed-set speaker-balanced per-clip macro-F1, under the same training/evaluation IDs, seed 42, up-to-10-second condition and 80% labeled training groups for each pair. The tasks are separate and cannot supply an overall Portuguese dialect-accuracy number.

National fusion-minus-D27 is +0.081843, with paired 95% percentile interval [-0.006910, +0.250248]. Fusion-minus-D37 is +0.041963 [-0.006438, +0.100953]. Both intervals include zero; no superiority or SOTA claim follows. The regional difference from D27 is -0.045667 [-0.088217, -0.003820]; its positive difference from the weaker D37 is +0.144787 [+0.054154, +0.247324]. These descriptive intervals use 1,000 paired class-stratified supplied-group draws, preserving duplicate-draw multiplicity and every original per-clip outcome.

The formula and exact component run IDs were committed before either fused campaign score was computed. The idea is adaptive because the component results were already visible. Synthetic controls tested pairing and resampling, not the campaign's fused performance. The analysis ran from integrated code `dae464d6782e28c7cf351e0ee403388aa863873b`. Confidence is uncalibrated, and no new audio evidence or speaker-level utterance averaging is used.

The national point warrants considering a runnable candidate and independently frozen evaluation. The regional outcome does not support replacing its original fusion with this rule. A saved-probability calculation alone is not a deployable/refittable model and does not automatically alter selection. No ratio search will be inferred from this result.

- [National metrics, source hashes, anonymous probabilities and figures](69d2da1b7ff37c89-fixed-four-encoder/REPORT.md)
- [Regional metrics, source hashes, anonymous probabilities and figures](37866920d3e65e11-fixed-four-encoder/REPORT.md)
- [Prior declared protocol and exact reproduction commands](../../docs/methods/fixed-four-encoder-diagnostic.md)
