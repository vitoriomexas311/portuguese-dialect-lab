# Declared adaptive diagnostic: fixed four-encoder probability vote

Declared after seeing separate D27 and D37 validation scores, **before computing the combined scores**. This is an adaptive ensemble diagnostic, not an initial primary method, a new foundation-model family or a runnable final model. It adds zero to the primary method count. Any promising finding needs a separately implemented/refittable recipe and frozen held-out evaluation.

The sole declared formula is `p_four = 0.75 × p_original_D27 + 0.25 × p_D37`. Original D27 is the equal probability mean of independently trained XLS-R, WavLM and Whisper heads; therefore the formula gives each of those three and Qwen one quarter of the vote. This is fixed [soft voting](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.VotingClassifier.html), without fitted weights, calibration or a grid. No alternative ratio, subset or C variant is searched in this diagnostic.

The two declared pairs are:

| Task | Original default-C D27 source | D37 source |
|---|---|---|
| Two national varieties | `D27-dev-s42-20261201T174247145689+0000` | `D37-dev-s42-20261201T195124001838+0000` |
| Five Brazilian regional self-reports | `D27-dev-s42-20261201T182806859006+0000` | `D37-dev-s42-20261201T195006579961+0000` |

Both pairs use seed42, up-to10s clips and80% labeled training groups under the original150/50 screening caps. The module requires completed **dev** JSON, identical ordered label lists, training/evaluation digests, seed, duration, fraction and track. Portable benchmark identities must agree, or a missing legacy identity requires an exact nonempty full-manifest digest match. Default estimator/checkpoint metadata is required. It aligns clips by anonymous ID, then demands identical group/reference annotation per clip; invalid probabilities, duplicate identities and nonconstant group labels fail. It recomputes each component F1 and checks the recorded score before combination.

Decision unit remains the original clip, with equal total weight per supplied contributor group. There is no additional audio, variable-budget utterance aggregation or source model training. All output labels are the original saved closed set; unknown Portuguese varieties are not invented or validated. Confidence stays uncalibrated.

For each task, report the three speaker-balanced macro-F1 values and fusion-minus-D27/fusion-minus-D37 differences. The paired percentile bootstrap uses1000 replicates, seed42, drawing whole groups with replacement **within reference class**. Each draw retains every original clip/probability from that group for all three outcomes, and repeated group copies receive distinct bootstrap IDs so multiplicity is preserved under speaker weighting. The95% intervals are descriptive uncertainty for these small fixed read-speech cohorts, not a formal superiority, independence or SOTA claim. Seeing component scores before declaration remains adaptive even though the mixing rule is now fixed.

The analysis reads saved JSON only, loads no model or audio, rejects sealed-test paths/splits and does not modify pipeline selection. Outputs retain anonymous fused probabilities, full source file/canonical hashes, run/code identities, weighting rule, complete metric tables, paired intervals and PNG/SVG figures. Status is `completed_diagnostic`; no detector method ID is assigned.

After code integration, the coordinator can authorize these exact commands from main:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python \
  -m ptdialect.probability_fusion_analysis \
  --d27 results/experiments/D27/D27-dev-s42-20261201T174247145689+0000.json \
  --d37 results/experiments/D37/D37-dev-s42-20261201T195124001838+0000.json \
  --output results/fusion --bootstrap 1000 --seed 42

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python \
  -m ptdialect.probability_fusion_analysis \
  --d27 results/experiments/D27/D27-dev-s42-20261201T182806859006+0000.json \
  --d37 results/experiments/D37/D37-dev-s42-20261201T195006579961+0000.json \
  --output results/fusion --bootstrap 1000 --seed 42
```

Four synthetic controls cover source pairing/parameter/test guards, permutation-safe alignment, repeated-group multiplicity and paired identical-outcome intervals. They do not compute the campaign's fusion scores or substitute for the declared analysis.
