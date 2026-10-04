# Paired downstream uncertainty

The comparison unit is the independent speaker group, preserving every selected
clip from a sampled speaker. Runs must have exactly the same clip IDs, speaker
IDs, reference labels, Portuguese and English references, and English provenance.
The script rejects mismatched cohorts instead of comparing unmatched averages.

`ptdialect.downstream_comparison` computes paired differences (A minus B) with
1,000 percentile-bootstrap samples, seed 42, stratified by each speaker's set of
reference labels. Repeated bootstrap draws create independent cluster copies for
speaker-weighted metrics. Its public JSON contains counts, reference/cohort
digests, point differences and 95% intervals; prediction text remains private.

Portuguese transcription uses speaker-then-label macro normalized WER, where
negative differences favor A. English translation uses corpus chrF++ and
SacreBLEU, where positive differences favor A, with verified human reference
provenance. Direct speech translation can be compared with a text-translation
cascade for English quality, but its English output is never scored as
Portuguese transcription. Empty decoded strings remain real model outputs.

```bash
.venv/bin/python -m ptdialect.downstream_comparison \
  .artifacts/asr-studies/RUN_A/predictions.jsonl \
  .artifacts/asr-studies/RUN_B/predictions.jsonl \
  results/downstream-comparisons/UNIQUE_COMPARISON.json
```

Choose recipes on development data and commit the choice before sealed tests.
Intervals describe sampling variation on the available speakers. They do not
correct for the adaptive development search, measure human semantic adequacy,
or establish performance on unrepresented dialects. A few sentences per speaker
and the small number of speakers in some labels remain material limitations.
