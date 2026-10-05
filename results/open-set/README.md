# Confidence does not establish unseen-label coverage

Withholding one of the five regional labels from training exposed a substantial rejection gap. At thresholds retaining at least 90% of known-class development contributor weight, **90.0–97.5% of unknown weight was accepted by D11, and 65.0–97.8% by D27**. The best AUROC point estimate was 0.749; several fits were below chance. These are ten related exploratory diagnostics, not independent validations or a worldwide OOD evaluation. They do not justify identifying thirty dialects from confidence alone.

![Novelty and false acceptance after withholding a label](regional-label-holdout.png)

| Withheld category | Unknown groups / clips | D11 novelty AUROC [95% CI] | D27 novelty AUROC [95% CI] | D11 unknown accepted | D27 unknown accepted |
|---|---:|---:|---:|---:|---:|
| Interior SP | 2 / 21 | 0.684 [0.543, 0.853] | 0.335 [0.126, 0.511] | 92.5% | 95.0% |
| Mineiro | 3 / 41 | 0.520 [0.392, 0.654] | 0.417 [0.236, 0.678] | 91.3% | 96.5% |
| Nordestino | 3 / 16 | 0.524 [0.349, 0.663] | 0.606 [0.497, 0.729] | 90.0% | 82.2% |
| Carioca | 3 / 40 | 0.403 [0.191, 0.591] | 0.406 [0.151, 0.637] | 93.3% | 97.8% |
| Paulistano | 2 / 24 | 0.605 [0.550, 0.663] | 0.749 [0.632, 0.848] | 97.5% | 65.0% |

AUROC treats the removed label as unknown-positive and uses `1-max_probability`. A value of 0.5 is chance ranking; above-chance ranking still need not produce useful rejection at the chosen operating threshold. Unknown false acceptance and known coverage use inverse-clips-per-contributor weights. Each removed label has only two or three development accounts, so intervals are weak and conditional. The account groups are not verified individual people.

The exact original 327 labeled train rows and 142 development rows were retained before masking. For each fit, every train row of the removed class was excluded before scaler/classifier fitting, leaving four sorted known classes; no unknown training row or unlabeled-pool observation fitted any component. There was no novelty classifier, unknown-class fit, temperature tuning, or development-learned fusion. Gold unknown examples never became a known gold class. D11 uses unchanged frozen Whisper-small; D27 uses the same XLS-R/WavLM/Whisper blocks with fixed equal averaging and its existing linear recipe.

Known-class development confidences alone selected the largest observed threshold giving at least 90% empirical weighted coverage. Ties/individual clip weights yielded achieved coverage of 90.25–93.50% for D11 and 90.34–90.86% for D27. The same known development examples select the threshold and report these diagnostic scores, so this calibration is reused and optimistic. Unknown examples did not select the threshold; their labels were used only for evaluation. Known accuracy with rejections counted wrong ranged from 37.2–48.7% for D11 and 41.7–55.9% for D27; accepted-only accuracy is a distinct field in the JSON/CSV.

Each fit used 1,000 complete-contributor bootstrap draws, stratified separately by each original reference class, counting repeated group copies with unit mass. All metric intervals had 1,000 valid draws. Heads and thresholds stayed fixed. These intervals omit training uncertainty, community variability and cohort selection; they are not random-seed-only intervals. Do not select an unknown threshold from this table or average the ten fits as independent experiments.

All actual fits ran integrated source `1826c1b1d669c3ed7626c0229c1fda79493db2e9`, after the protocol/source commits, in 14.25 seconds with one BLAS thread. Both encoder construction and waveform loading were patched to raise; all features came from the existing cache. No model/audio download, encoder inference, sealed test access, benchmark/split mutation or additional training corpus was involved. The later rendering-only commit `8a73826` moved the legend clear of interval bars, and `8dfa389` normalized SVG whitespace; all scores/source digests remain the original integrated run. PNG was visually inspected, SVG parsed, and all 1,420 ordinal-alias probability rows reproduce their thresholds/metrics. No raw audio, transcript, path or original clip/contributor ID is published here.

The categories include broad Nordestino and self-reported city/regional labels of unequal resolution. Shared source, read prompts and recording nuisance can affect confidence; this is a within-corpus label-withholding stress test, not a sample of African/Asian Portuguese or truly new recording conditions. The result supports retaining explicit unsupported targets and a need for representative unknown-community data. It does not establish that another novelty method cannot work.

Files: [aggregate audit with identities, support, thresholds and intervals](audit.json), [summary CSV](summary.csv), [ordinal-alias predictions](anonymous-predictions.csv), [standalone SVG](regional-label-holdout.svg), [output QA and hashes](qa.json). [Declared protocol](../../docs/methods/open-set-protocol.md), [implementation](../../src/ptdialect/open_set.py), [worldwide coverage](../coverage/README.md), [regional nuisance controls](../controls-regional/README.md).

Reproduce from integrated main with pre-existing caches (this performs ten cheap fits; it fails on any missing cache):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=src \
.venv/bin/python -m ptdialect.open_set
```
