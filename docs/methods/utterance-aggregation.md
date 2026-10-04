# Variable-budget aggregation of saved read utterances

This diagnostic asks whether several retained read utterances from the same supplied speaker group produce a more useful variety decision than individual clip predictions. It uses completed **validation** prediction JSON only, trains no model and creates no new detector method ID. It is neither a continuous thirty-second speech experiment nor a new measurement of the original ten-second-per-clip model accuracy.

`ptdialect.aggregation_analysis` requires explicit run paths, not a sweep through sealed-test files. Known test filenames and any non-development phase are rejected. Provide one configuration per method. All inputs must match exact labels, training/evaluation digests, duration cap, labeled fraction, seed and benchmark track, plus the saved clip→speaker→reference mapping. A supplied speaker group must have one constant reference label, and every declared class must have saved validation support. These controls prevent combining a favorable national-variety model with a different regional task or silently changing contributors.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
python -m ptdialect.aggregation_analysis \
  --runs results/experiments/D27/<fine-dev>.json \
         results/experiments/D02/<matching-fine-dev>.json \
         results/experiments/D11/<matching-fine-dev>.json \
  --bootstrap 1000 --seed 42 --output results/aggregation
```

Run only after the code is integrated and the coordinator allocates this inexpensive analysis. It reads no audio, manifest, model checkpoint or feature cache. Original JSON records remain unchanged. The output includes source run paths/digests, source/analysis commits, label order, clip-count distribution, exact scores, percentile intervals and a paired PNG/SVG chart.

## Two different output units

First recompute speaker-weighted per-clip macro-F1 from saved probabilities, giving each supplied speaker equal total weight. It must agree numerically with the stored validation score. Then average **probability vectors**, not hard predicted labels, across all available retained read clips for each speaker and emit one prediction per group. Every group has equal weight in the aggregated macro-F1.

If a group supplies twenty clips while another supplies one, the aggregated outputs use very different evidence amounts. The original clip condition remains an upper cap on each input file's processed prefix; it does not fix cumulative evidence per aggregated output. Actual per-group audio seconds are absent from saved prediction JSON, so the analysis reports clip counts and leaves duration unknown. A clip-count-times-cap bound must not be advertised as observed speech duration or a continuous recording.

Contributor hashes identify supplied dataset groups, not independently verified people. Repeated reading sessions, prompts, recording equipment and self-reported region can remain confounded. Averaging can improve one model while worsening another; a gain does not prove a better pronunciation representation or justify presenting the aggregated score as the model's existing fixed-duration accuracy.

## Paired speaker bootstrap

Resample complete speaker groups with replacement **within reference class**, preserving the original group count per class. For every draw, compare the two outcome rules on the same sampled groups. Copy all of that group's utterance rows for the per-clip score, but assign a fresh bootstrap group ID to every repeated draw. This preserves multiplicity while retaining equal total weight per sampled group copy. The aggregated rule uses the corresponding sampled mean-probability vectors.

Report the 2.5th and 97.5th percentiles of aggregated-minus-per-clip macro-F1 over 1,000 replicates. This is a paired class-stratified percentile interval under the observed cohort, not a formal state-of-the-art or significance claim. With thirteen groups across five labels, some strata contain very few contributors; intervals are discrete and cannot resolve population-level performance or source generalization reliably.

The chart keeps original and aggregated points connected by method and places the difference intervals alongside them. Its title states actual contributor/label counts and the observed retained-read-clip budget range. No held-out test outcome selects configurations or appears in this diagnostic.

## What could be learned

A favorable result can motivate a separate study of requesting more speech when a variety decision is uncertain. It does not validate that product policy. A useful follow-up would collect independent continuous speech, predefine equal 3/10/30-second conditions, retain unseen speakers and sources, and compare aggregation/temporal models under the same audio budget. The current analysis is explicitly retrospective, read-speech-specific and validation-only.

Four lightweight controls passed before real analysis: mean-probability aggregation records its changed variable budget; failed/test phases and mixed group references are rejected; repeated bootstrap draws receive distinct IDs; and mismatched cohorts or clip/reference pairings cannot combine. Their synthetic scores verify arithmetic/isolation, not Portuguese quality. See [cohort reporting](cohort-reporting.md) and [speaker-bias literature](literature-map.md) for related interpretation limits.
