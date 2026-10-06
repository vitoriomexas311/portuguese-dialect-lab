# Frozen Qwen audio-tower detection: measured outcomes

**Negative regional finding:** D37 macro-F1 is 0.324384 on five Brazilian self-report labels, below the matched fusion/Whisper baselines. It is not promoted for regional detection. National-variety separation is much stronger, but is a different easier task and does not validate worldwide Portuguese dialect coverage.

![Separate matched validation comparisons](comparison.png)

[SVG](comparison.svg) · [Saved source/identity/event table](source.json) · [Real resource gate](../qwen-encoder-probe.json)

Older runs missing a portable benchmark ID are included only when their full nonempty manifest digest exactly matches D37 and every other listed cohort field matches; the source table marks that proof. Original result JSON is not modified.

These are single-seed closed-set development points, with the highest observed configuration per named comparator. C/checkpoint variants are retained below; adaptive maxima are not independent assessment. No test audio, new significance claim or calibration guarantee is involved.

## National varieties

Labels: `pt-BR, pt-PT`. Training: 236 clips / 41 groups; development: 79 clips / 18 groups.

Training digest `b934b36c4bee6deb5f65c861c2cf949e14d0386c685084984268b0f140a3d564`; evaluation digest `b3fbaa6d7e91742be5f47d5ec271e957375c30637f766cb3a52014bbdc1bb2fa`.

| Method | Macro-F1 | C override | Checkpoint override | Exact saved evidence |
|---|---:|---|---|---|
| D02 | 0.745255 | `{"C": 10}` | `{}` | [D02-dev-s42-20261201T174904495426+0000](../../experiments/D02/D02-dev-s42-20261201T174904495426+0000.json) |
| D09 | 0.857752 | `{}` | `{}` | [D09-dev-s42-20261201T172224768160+0000](../../experiments/D09/D09-dev-s42-20261201T172224768160+0000.json) |
| D11 | 0.943249 | `{}` | `{}` | [D11-dev-s42-20261201T172532816753+0000](../../experiments/D11/D11-dev-s42-20261201T172532816753+0000.json) |
| D27 | 0.898640 | `{}` | `{}` | [D27-dev-s42-20261201T174247145689+0000](../../experiments/D27/D27-dev-s42-20261201T174247145689+0000.json) |
| D34 | 0.946484 | `{}` | `{}` | [D34-dev-s42-20261201T174906167833+0000](../../experiments/D34/D34-dev-s42-20261201T174906167833+0000.json) |
| D37 | 0.938519 | `{}` | `{}` | [D37-dev-s42-20261201T195124001838+0000](../../experiments/D37/D37-dev-s42-20261201T195124001838+0000.json) |

## Brazilian regional self-reports

Labels: `pt-BR-interior_sp, pt-BR-minas_gerais, pt-BR-nordeste, pt-BR-rio_janeiro, pt-BR-sao_paulo`. Training: 327 clips / 29 groups; development: 142 clips / 13 groups.

Training digest `ed67d8b6c5d9f5c112c98cd1f43ddc133476a13131e88782e15014f04bc79655`; evaluation digest `72556a174eafc14759a24edf417a24465f55d1a3d52b2e46fedf8dfd2e97be1e`.

| Method | Macro-F1 | C override | Checkpoint override | Exact saved evidence |
|---|---:|---|---|---|
| D02 | 0.415719 | `{}` | `{}` | [D02-dev-s42-20261201T175337820616+0000](../../experiments/D02/D02-dev-s42-20261201T175337820616+0000.json) |
| D09 | 0.380710 | `{}` | `{}` | [D09-dev-s42-20261201T180100160322+0000](../../experiments/D09/D09-dev-s42-20261201T180100160322+0000.json) |
| D11 | 0.394262 | `{}` | `{}` | [D11-dev-s42-20261201T180514951002+0000](../../experiments/D11/D11-dev-s42-20261201T180514951002+0000.json) |
| D27 | 0.514838 | `{}` | `{}` | [D27-dev-s42-20261201T182806859006+0000](../../experiments/D27/D27-dev-s42-20261201T182806859006+0000.json) |
| D34 | 0.214426 | `{}` | `{}` | [D34-dev-s42-20261201T182823289278+0000](../../experiments/D34/D34-dev-s42-20261201T182823289278+0000.json) |
| D36 | 0.502717 | `{}` | `{}` | [D36-dev-s42-20261201T192158589547+0000](../../experiments/D36/D36-dev-s42-20261201T192158589547+0000.json) |
| D37 | 0.324384 | `{}` | `{}` | [D37-dev-s42-20261201T195006579961+0000](../../experiments/D37/D37-dev-s42-20261201T195006579961+0000.json) |

## Actual resource/timing evidence

| Event | Rows | Uncached / cached | Inference seconds | Audio seconds | Inference RTF | Sampled RSS GiB | Metal peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Two-clip training pilot | 2 | 2 / 0 | 1.205 | 20.000 | 0.060242 | 0.789 | 2.920 |
| Regional cohort extraction | 558 | 556 / 2 | 29.773 | 2585.952 | 0.011513 | 1.538 | 2.920 |
| National cohort extraction | 379 | 333 / 46 | 15.203 | 1608.316 | 0.009453 | 1.540 | 2.920 |

Pilot total wall time 5.18 s; regional screening 37.01 s; national screening 20.60 s. Model-load times are separately recorded in source events. Steady-state full-batch inference is faster than the cold two-clip extrapolation; the pilot was a resource gate, not a reliable throughput distribution. Timings synchronize MLX work and include native mel, tower and pooling, excluding canonical waveform preparation, model loading and cache I/O. Metal allocator and sampled RSS are separate overlapping measures, not summed memory accounting. No CPU/GPU speed equivalence is claimed; the existing CPU-only near-tie cost table leaves this frontend unknown.

The first regional batch reused 2 pilot vectors. The national batch reused 46 vectors with identical audio/config identity; legitimate cross-cohort feature reuse does not consume labels or train a representation on development data. Heads fit training rows only. All vectors are 2,048-dimensional, finite and keyed by original audio hash, fixed model revision, runtime/source and preprocessing identity. Model assets and vectors remain ignored local artifacts.

Both saved trusted classifier artifacts were inspected without speech inference: correct 2,048 input width, exactly one Qwen identity and explicit official revision 5eb144179a02acc5e5ba31e748d22b0cf3e303b0. No decoder/transcription inference or English translation was evaluated by these runs. These results cannot establish an ASR quality ranking.
