# Retrospective active-learning simulation

Eighteen completed records compare six acquisition strategies across seeds 17, 42 and 73, using frozen Whisper features and the same held-out development cohort. These are simulations that reveal existing Common Voice pt-BR/pt-PT corpus self-reports, not live annotation, newly expert-adjudicated dialect labels or a demonstration of thirty-variety coverage.

All records share benchmark identity `ea2045fc66ba4107faaaff6a95a124950a110031d62fde17cc8b3bce37156f98` and evaluation digest `b3fbaa6d7e91742be5f47d5ec271e957375c30637f766cb3a52014bbdc1bb2fa`. Each seed's initial labeled-set digest matches across all six strategies. Evaluation contains 79 clips from eighteen anonymous contributor accounts; those groups do not enter the acquisition pool.

## Recorded learning-curve results

The metric is normalized area under speaker-balanced macro-F1 versus actual acquired audio fraction, integrated across each run's recorded approximately 10%–50% budget interval. Larger is better within this matched simulation. Seed-score links open the complete original JSON; no result JSON was altered for this summary.

| Strategy | Seed 17 AULC | Seed 42 AULC | Seed 73 AULC | Mean | Observed range |
|---|---:|---:|---:|---:|---:|
| Random | [0.868135](ea2045fc66ba-whisper/random-s17-20261201T173900360775+0000.json) | [0.801022](ea2045fc66ba-whisper/random-s42-20261201T173900360775+0000.json) | [0.815512](ea2045fc66ba-whisper/random-s73-20261201T173900360775+0000.json) | 0.828223 | 0.801022–0.868135 |
| Entropy | [0.878367](ea2045fc66ba-whisper/entropy-s17-20261201T173900360775+0000.json) | [0.847334](ea2045fc66ba-whisper/entropy-s42-20261201T173900360775+0000.json) | [0.851170](ea2045fc66ba-whisper/entropy-s73-20261201T173900360775+0000.json) | 0.858957 | 0.847334–0.878367 |
| Margin | [0.878367](ea2045fc66ba-whisper/margin-s17-20261201T173900360775+0000.json) | [0.847334](ea2045fc66ba-whisper/margin-s42-20261201T173900360775+0000.json) | [0.851170](ea2045fc66ba-whisper/margin-s73-20261201T173900360775+0000.json) | 0.858957 | 0.847334–0.878367 |
| Core-set | [0.795682](ea2045fc66ba-whisper/coreset-s17-20261201T173900360775+0000.json) | [0.787492](ea2045fc66ba-whisper/coreset-s42-20261201T173900360775+0000.json) | [0.799117](ea2045fc66ba-whisper/coreset-s73-20261201T173900360775+0000.json) | 0.794097 | 0.787492–0.799117 |
| Committee | [0.793189](ea2045fc66ba-whisper/committee-s17-20261201T173900360775+0000.json) | [0.772393](ea2045fc66ba-whisper/committee-s42-20261201T173900360775+0000.json) | [0.867521](ea2045fc66ba-whisper/committee-s73-20261201T173900360775+0000.json) | 0.811034 | 0.772393–0.867521 |
| Projected/capped BADGE | [0.902362](ea2045fc66ba-whisper/badge-s17-20261201T173900360775+0000.json) | [0.884605](ea2045fc66ba-whisper/badge-s42-20261201T173900360775+0000.json) | [0.762888](ea2045fc66ba-whisper/badge-s73-20261201T173900360775+0000.json) | 0.849951 | 0.762888–0.902362 |

Entropy exceeds random by 0.030734 in mean AULC. Paired differences for seeds 17/42/73 are +0.010231, +0.046312 and +0.035658. Three seeds and one small development cohort do not support a significance or population-level superiority claim; observed ranges overlap, and BADGE has substantial seed sensitivity.

For two-class normalized probabilities, predictive entropy and the smallest top-two margin induce the same uncertainty ordering apart from numerical/tie handling. The recorded per-round metrics, acquired durations and AULC match exactly for entropy and margin at each seed. They provide one uncertainty-selection outcome here, not two independent confirmations or two newly discovered detector methods.

## Budget and acquisition interpretation

The training pool contains 1,464.028 seconds of retained audio under the ten-second clip cap. Initial acquired durations span 143.484–145.908 seconds. Final durations span 724.456–731.868 seconds, with 21–31 acquired contributor groups. Actual intervals differ slightly because whole speakers are indivisible; AULC is normalized over each run's actual endpoints rather than an invented exact common budget. Use the existing [learning-curve figure](../figures/active-learning.png) with those actual budgets.

Queries reveal every retained clip belonging to a selected speaker and charge that group's retained audio once. The initial seed deliberately includes each class using existing labels, an oracle-assisted research setup. No human labeling time, payment, annotation disagreement, turnaround or recruitment cost was measured. Audio-duration budgets are a simulation convention, not demonstrated annotation-cost savings.

The classifier refits training-only scaling and a balanced logistic head as labels are revealed. Acquisition never receives development labels. The committee varies regularization across three heads; BADGE uses a fixed 128-dimensional projection and at most 100 k-means++ centers, so it is an explicit approximation to the [original method](https://arxiv.org/abs/1906.03671). [Core-set research](https://arxiv.org/abs/1708.00489) motivates geometric diversity without establishing Portuguese gains.

Records identify commits `86f06611bb130208fba4c982a1b3381cb995956d` and `53772aef9effcf9446d1547ec681cafa759454e2`; the active-learning, metric and feature source files are identical between those commits. This summary verified matched benchmark/evaluation identities, common initial sets by seed and all eighteen completed statuses. Feature-selection and strategy comparisons remain adaptive development evidence, not an untouched final test assessment. Runtime fields omit real annotation delays and must not be presented as a complete live acquisition system's cost.
