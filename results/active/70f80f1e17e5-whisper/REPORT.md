# Negative exploratory regional active-learning result

**None of the tested acquisition selectors improves mean learning-curve area over random acquisition in this three-seed, five-label regional simulation.** This is validation evidence, not a significance claim or a general rejection of active learning.

Eighteen runs completed using cached Whisper representations: six strategies × seeds 17/42/73. They share benchmark identity `70f80f1e17e5e25b31f23c13de17b8663cb1e7d1b0c30e112730767e551f9a57` and development digest `72556a174eafc14759a24edf417a24465f55d1a3d52b2e46fedf8dfd2e97be1e`. The training pool has 416 retained clips from 36 contributor groups; development has 142 clips from thirteen separate groups. Labels are `pt-BR-interior_sp`, `pt-BR-minas_gerais`, `pt-BR-nordeste`, `pt-BR-rio_janeiro` and `pt-BR-sao_paulo`—exploratory self-reports with overlapping geographic scope, not thirty adjudicated dialects.

| Acquisition strategy | Seed 17 AULC | Seed 42 AULC | Seed 73 AULC | Mean | Observed seed range |
|---|---:|---:|---:|---:|---:|
| Random acquisition | 0.339007 | 0.203354 | 0.244767 | **0.262376** | 0.203354–0.339007 |
| Projected/capped BADGE | 0.337247 | 0.225479 | 0.160579 | 0.241102 | 0.160579–0.337247 |
| Core-set | 0.270121 | 0.227074 | 0.203450 | 0.233548 | 0.203450–0.270121 |
| Margin | 0.342619 | 0.157555 | 0.156598 | 0.218924 | 0.156598–0.342619 |
| Committee | 0.254033 | 0.178103 | 0.165348 | 0.199162 | 0.165348–0.254033 |
| Entropy | 0.306235 | 0.137706 | 0.144710 | 0.196217 | 0.137706–0.306235 |

“Random” is random **acquisition** followed by the same fitted classifier, not random predictions. The observed ranges are across three seeds, not confidence intervals. Unlike the two-class national task, entropy and margin can produce different orderings for five classes, and they do differ here. Do not transfer the national simulation's favorable uncertainty-selection result to this regional task.

![Regional-only saved learning curves](regional-active-learning.png)

[SVG](regional-active-learning.svg) · [JSON summary and input file hashes](summary.json) · [Reproduction script](reproduce_summary.py). These files are local to this cohort and do not overwrite national graphs.

## Actual budgets and limitations

The pool contains 1,954.892 capped audio seconds. An oracle-assisted seed deliberately includes each class and reveals whole retained contributor groups. That requirement overshoots a nominal 10% start for seeds 17 and 42: initial budgets are 400.032 s (20.46%), 429.076 s (21.95%) and 190.764 s (9.76%), respectively. Initial sets are identical across all six strategies within a seed, and each query charges a whole contributor group once.

Final budgets range 958.608–977.284 s, with sixteen to twenty-two acquired groups. AULC integrates and normalizes over each run's **actual** budget interval; intervals differ across seeds and are not an invented common 10%–50% window. The figure therefore shows separate seed panels with actual audio minutes. Small numbers of contributors per label, read prompts, channel/voice effects and noisy geographic self-report can dominate model uncertainty and acquisition decisions.

This is retrospective label revelation from existing corpus annotations. No human annotation, new audio recruitment, continuous-speech experiment, test-audio evaluation or extra independent detector method was performed. Results motivate further data/label-quality work, not a claim that sophisticated selection is better or that prospective annotation costs were measured.

## Execution provenance

Every run records integrated code commit `d998a7ae60c22bedbf0709d2289b08b3de22a9bf`. Preflight verified all 558 required feature objects under the current CPU/ten-second identity: Whisper revision `973afd24965f72e36ca33b3055d56a652f456b4d`, extractor source hash `15b0d3e909af135d144960b0c6c468312785bd758d28846baae04fae2d1ec9ae`, float32/16 kHz, transformers 4.57.6, torch 2.15.0, numpy 2.4.6, librosa 0.11.0 and soundfile 0.14.0. Execution used one BLAS/OpenMP thread and an encoder-constructor guard; no cache miss could start an encoder.

The original eighteen JSON records were committed individually and remain unchanged. Re-run `python reproduce_summary.py` from this directory to rebuild summary data/figures from saved results only. The national summary and graphs remain separate. The concurrent D35 training source and all frozen model modules were untouched.
