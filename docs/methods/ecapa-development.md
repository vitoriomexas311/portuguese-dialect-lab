# Genuine ECAPA D31: completed, no development improvement

The genuine official ECAPA probe completed both planned development runs. Speaker-balanced macro-F1 was **0.3354** on five regional categories and **0.6699** on two national varieties. The fixed D27 comparison was **0.5148** and **0.8986**, respectively. These single-seed development point estimates do not establish statistical significance or test/generalization performance; they provide no reason to promote D31 over those comparators in this screen. D31 remains one supplemental configuration, not a replacement for a blocked primary method or two methods because two cohorts ran.

![ECAPA and D27 development comparison](../../results/figures/ecapa-development.png)

| Cohort | Labeled train clips / groups | Dev clips / groups | D31 macro-F1 | D27 macro-F1 | D31 − D27 |
|---|---:|---:|---:|---:|---:|
| Five regional categories, exploratory | 327 / 29 | 142 / 13 | 0.3354 | 0.5148 | −0.1795 |
| Two national varieties, primary | 236 / 41 | 79 / 18 | 0.6699 | 0.8986 | −0.2287 |

All within-cohort manifest identities, train/eval digests, class orders, seed42, ten-second condition, .8 grouped labeled fraction and cap150/50 counts matched D27. Regional D27 has the same frozen core extractor hash `15b0d3e9…`. National D27's earlier core hash is `00c2d90a…`; a Git source audit found only the addition of `MODEL_REVISIONS` immutable-pin lookup/validation, with extraction mathematics unchanged. Model pretraining, representation width and D27's three-head fusion are substantive method differences, so this is a detector-recipe comparison, not a controlled single-factor explanation of the score gap. The CV17 cohorts overlap account/audio data and have different label resolution; they are not independent confirmations of worldwide dialect accuracy.

The dependency block was resolved with exactly five optional additions while all 69 existing installed package versions stayed unchanged. Actual inference used SpeechBrain 1.1.2, TorchAudio 2.11.1, Torch 2.15.0 and immutable model revision `0f99f2d0ebe89ac095bcc5903c4dd8f72b367286`. Every cached original model file and its default-main ref was verified against the staged hashes before each parent/child operation. HF/Transformers offline mode remained enabled. The integrated dispatcher identity includes optional package versions and helper SHA `d565d8f8e1c4a18de694d4371c6de7bf94dbc51f904411cbe3be7e216b0b4542`; standard run identities and serialized head artifacts retain it. No core extractor, dispatcher, model file, cached branch ref or library source was changed by this study.

The explicit coordinator allocation was `root-D31-20261201T1956`; there was one CPU speech-model job at a time. The resource smoke used two TRAIN clips, with genuine two uncached finite 192-element features. It passed in 6.00 seconds, native peak 0.925 GiB, model load 1.836 seconds and inference 0.238 seconds on 19.08 seconds of audio. Its conservative forecast for both full cohorts was 185.33 seconds against the fixed 1,800-second planning limit. This smoke has no dialect, ASR or verification quality score.

| Actual full operation | Regional | National |
|---|---:|---:|
| Wrapper wall seconds | 46.80 | 30.52 |
| Feature extraction seconds, including cache/I/O | 42.58 | 26.81 |
| Classifier fitting seconds | 0.0156 | 0.0064 |
| Native peak RSS, GiB | 1.223 | 1.124 |
| Sampled descendant peak RSS, GiB | 1.120 | 1.114 |
| Requested feature rows | 558 | 379 |
| Computed rows / cache hits | 558 / 0 | 333 / 46 |
| Uncached processed audio seconds | 2,605.952 | 1,608.316 |
| Model-call inference seconds | 37.601 | 23.113 |

The national run reused 46 identical audio/config feature cache objects from the regional run; those are cache hits, not extra independent inference measurements. The exact canonical labeled mask, unused train pool and development sets were preserved. The standard runner extracts its pool rows for shared feature construction but D31 does not fit those pool examples. Model-call timings exclude decoding/cache serialization and must not be presented as complete deployment latency. All operations stayed below the external time/RSS guards; native peak and sampled descendant RSS differ because they measure different things and sampling can miss transients.

The regional run and smoke executed integrated `df0b8bc7ba31ca144d7149f1fd23c71a9f273dd3`; national executed `99c19dead4255dc58afd493d96bf98ac8716cac8` after unrelated native-quality-queue/development-view commits. Those commits changed no ECAPA extractor, dispatcher or estimator source; both runs have the same gated feature identity. Each full run used the original train-only standardized balanced logistic D31 head, C=1, seed42, bootstrap0 and uncalibrated development probabilities. No sealed test audio/quality, unknown-community benchmark, transcript feature, ASR decoder, new corpus, hyperparameter sweep or encoder fallback was used. All child and watchdog processes exited before the model slot was released.

The [Apache-2.0 official model](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/tree/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286) was trained for speaker discrimination on VoxCeleb. A pretrained speaker embedding is not a pretrained Portuguese-dialect classifier. This tested probe performed poorly relative to D27 here; that does not establish a causal reason or exclude other speaker-aware objectives. Regional account self-report, sparse held-out speakers, read-speech and recording/prompt confounds remain. No extra Portuguese target gained validated data coverage from running D31.

Evidence: [matched comparison audit](../../results/infrastructure/ecapa-comparison.json), [full computation events](../../results/infrastructure/ecapa-development-costs.json), [smoke gate](../../results/infrastructure/ecapa-smoke-20261201T195651445624+0000.json), [regional watchdog](../../results/infrastructure/ecapa-fine-20261201T195717514286+0000.json), [national watchdog](../../results/infrastructure/ecapa-national-20261201T195818481802+0000.json), [regional detector result](../../results/experiments/D31/D31-dev-s42-20261201T195719512521+0000.json), [national detector result](../../results/experiments/D31/D31-dev-s42-20261201T195820285935+0000.json), [standalone SVG](../../results/figures/ecapa-development.svg), [QA](../../results/infrastructure/ecapa-output-qa.json).

[Protocol and exact gated commands](ecapa-run-protocol.md), [dependency/staging audit](ecapa-feasibility.md), [D31 specification](registry/D31.md). The aggregate figure can be reproduced without model/audio access using `python scripts/render_ecapa_results.py`.
