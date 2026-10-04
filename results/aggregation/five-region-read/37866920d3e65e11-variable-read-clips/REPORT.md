# Variable-budget read-utterance aggregation: validation diagnostic

142 saved clips, 13 supplied contributor groups, 5 self-reported labels. Each group supplies 1–20 retained read clips.

This changes audio evidence per output and the prediction unit. It is **not continuous thirty-second speech and not the original ten-second-per-clip model accuracy**. Actual cumulative per-group audio durations are unavailable in saved prediction JSON.

![Variable-budget paired diagnostic](paired-comparison.png)

[Vector figure](paired-comparison.svg) · [Complete source/interval evidence](analysis.json)

| Method | Speaker-weighted per-clip F1 | All read clips/group F1 | Difference | Paired percentile interval |
|---|---:|---:|---:|---|
| D02 | 0.415719 | 0.550476 | +0.134757 | [+0.061321, +0.218664] |
| D11 | 0.394262 | 0.388571 | -0.005691 | [-0.123229, +0.090482] |
| D27 | 0.514838 | 0.640000 | +0.125162 | [-0.015142, +0.238877] |

The same speaker groups and outcomes are resampled together within reference class. Repeated group draws get distinct bootstrap identities so their multiplicity is preserved. With few groups per class, intervals are discrete and do not justify a formal state-of-the-art or superiority claim.

Some models may benefit while another worsens. These results motivate testing whether requesting more independent speech helps an ambiguous dialect decision; they do not establish a continuous-audio policy. A future study needs fixed duration conditions, independent continuous recordings and held-out speakers/sources. No new method ID or additional completed detector is counted.

Source validation evidence:
- [D02-dev-s42-20261201T175337820616+0000](../../../experiments/D02/D02-dev-s42-20261201T175337820616+0000.json)
- [D11-dev-s42-20261201T180514951002+0000](../../../experiments/D11/D11-dev-s42-20261201T180514951002+0000.json)
- [D27-dev-s42-20261201T182806859006+0000](../../../experiments/D27/D27-dev-s42-20261201T182806859006+0000.json)
