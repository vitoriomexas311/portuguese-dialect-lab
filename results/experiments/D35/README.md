# Actual regional encoder adaptation result

The first D35 study completed all three allowed epochs. It **did not improve
regional validation quality**. These results concern five Brazilian regional
self-report categories, 327 labeled training clips from 29 contributor groups,
and 142 development clips from 13 unseen contributor groups. They do not
establish worldwide dialect coverage or a final held-out test result.

| Matched seed-42 validation configuration | Speaker-balanced macro-F1 |
|---|---:|
| D11 frozen Whisper-small encoder + linear head | 0.394 |
| D27 equal-weight frozen encoder ensemble | 0.515 |
| D35 Whisper-small encoder LoRA + class head | 0.356 |

![Actual adaptation loss and matched regional validation](adaptation-summary.png)

The adapter study used rank-8 query/value updates in the last two encoder
layers, with the full pretrained base frozen. The actual base-weight
fingerprint remained unchanged. The selected epoch was epoch 3 by development
loss, which decreased from 1.968 to 1.495. Decreasing loss alone did not establish
better classification than the frozen baselines.

The run took 1,942.23 seconds overall, including 1,784.59 seconds of training
and epoch-selection evaluation. Final development inference took 155.73 seconds
for 651.06 seconds of actual capped audio (RTF 0.239, excluding model loading).
Peak process RSS was 1,372,372,992 bytes. These are this run's observed values,
not a controlled cross-runtime speed comparison or a memory guarantee.

The actual saved local adapter was subsequently loaded through the strict
weights-only reader and used on one development clip. Its probability vector
matched the original saved prediction exactly (maximum absolute difference
0.0). This verifies artifact round-trip behavior; it is not another accuracy
evaluation. Model and optimizer checkpoints remain outside Git.

The original standalone writer omitted portable benchmark identity and complete
manifest digest fields. A separate metadata-only repair verified agreement with
the preexisting frozen D11 manifest and exact D35 train/dev ID digests, labels
and recipe, then added the portable identity. All original scores, predictions
and other fields were preserved. See the explicit
[repair provenance and limitation](../../infrastructure/lora-identity-backfill.json)
and [actual reload evidence](../../infrastructure/lora-actual-reload.json).

Reproduce the figure without models or audio:

```sh
.venv/bin/python results/experiments/D35/reproduce_summary.py
```

The scored run is
[D35-train-s42-20261201T183732545323+0000.json](D35-train-s42-20261201T183732545323+0000.json).
The [study recipe](../../../docs/methods/lora-study.md) records its bounded
optimization and throughput gate. One seed, a short training cap, small/noisy
self-report classes and development reuse limit inference about other adapter
recipes. This outcome does not establish that every fine-tuning approach fails.
