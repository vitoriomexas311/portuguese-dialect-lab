# Actual Portuguese-to-English evidence

The frozen DEV choice is **OPUS-MT after the selected Portuguese ASR policy**. All three candidates were then measured on the same heldout 100 human-reference utterances. Direct speech translation has the higher TEST point estimate; the two paired chrF++ intervals include zero, so these results do not establish superiority. TEST results do not change the frozen choice.

[Aggregate CSV](source-table.csv), [paired CSV](paired-table.csv), [source hashes and cohort bindings](sources.json), and [render QA](QA.md) retain the measurements behind every figure. No private transcripts, per-clip/account rows or audio are exported here.

## DEV selection cohort

50 read clips from 50 contributor accounts, each 3.390–8.046 seconds. These are reused selection data, not independent heldout evidence. The selected flag below comes from the committed selection, not a new ranking by this report.

| English candidate | Input path | DEV clips / accounts | chrF++ ↑ | BLEU ↑ | Frozen DEV choice |
|---|---|---:|---:|---:|---|
| Helsinki-NLP OPUS-MT ROMANCE-en | Actual policy ASR → text MT |50 / 50|73.6979|56.3572|Yes|
| MLX Qwen3-4B-Instruct-2507,4-bit | Actual policy ASR → text MT |50 / 50|67.1230|44.6178|No|
| Whisper large-v3 direct ST,whisper.cpp Metal | Audio → English |50 / 50|73.0576|55.7146|No|

![DEV 50 English quality](english-a60e2c8977608644/english-quality.png)

[DEV SVG](english-a60e2c8977608644/english-quality.svg). No DEV error bars were supplied. The actual conditional ASR policy executes on the cohort and allows generic fallback for abstentions/unsupported decisions; policy execution does not mean every utterance receives a dialect prompt or an alternate route. Direct ST translates the audio directly; its English output does not consume the Portuguese ASR hypothesis.

## Heldout TEST cohort

100 read clips from 100 contributor accounts, each 3.030–9.270 seconds, all with recorded human English-reference provenance. The3×100 outputs include zero empty translations. The green bars and their intervals identify only the frozen selected recipe; missing comparator marginal intervals are not zero uncertainty.

| English candidate | TEST clips / accounts | chrF++ ↑ | BLEU ↑ | Frozen selected |
|---|---:|---:|---:|---|
| OPUS-MT ROMANCE-en |100 / 100|69.4251|50.3834|Yes|
| MLX Qwen3-4B-Instruct-2507,4-bit |100 / 100|67.8530|44.5098|No|
| Whisper large-v3 direct ST |100 / 100|71.3307|52.9501|No|

![TEST 100 English quality](english-e01be99ae711a8fb/english-quality.png)

[TEST SVG](english-e01be99ae711a8fb/english-quality.svg). The frozen OPUS recipe's saved95% percentile intervals are chrF++[65.2469,73.2123] and BLEU[44.6292,56.2729].

## Saved paired comparisons

Every difference is frozen OPUS minus comparator on the same complete TEST 100 cohort. Positive values favor OPUS. These are the producer's existing 1000 stratified contributor-account bootstrap resamples with seed42, not newly calculated comparisons. The figure's shorthand “paired1000-speaker” means 1000 resamples of 100 account groups, not 1000 unique people. Contributor accounts are a proxy for speakers.

| Comparator | chrF++ difference |95% paired interval | BLEU difference |95% paired interval |
|---|---:|---:|---:|---:|
| Whisper large-v3 direct ST |−1.9055|[−4.6847,+0.9235]|−2.5667|[−7.1029,+1.9687]|
| MLX Qwen3 text MT |+1.5721|[−0.9005,+4.3011]|+5.8736|[+1.8582,+10.1377]|

![Saved paired English differences](english-e01be99ae711a8fb/english-paired.png)

[Paired SVG](english-e01be99ae711a8fb/english-paired.svg). Both chrF++ intervals span zero. The OPUS-minus-MLX BLEU interval is positive, a metric-specific result on this fixed cohort; no general superiority, multiplicity correction, adaptive-selection correction or deployment reselection is claimed.

## Runtime and scope

MLX retained 100 outputs in two fixed 50-string batches with two model loads and zero observed token-cap hits. OPUS used one model load, but its adapter does not expose per-output stopping reasons: token-cap hits are **unobservable**, not measured zero. These are bounded experimental runtime settings, not deployment latency estimates.

The executed Portuguese ASR policy's account-then-label macro normalized WER is 0.04323796 on this same English100 cohort. It is a different cohort from the 195-clip national ASR heldout evaluation; the numbers cannot be compared as a routing improvement. The shared Portuguese ASR diagnostic does not measure the direct-ST candidate's English quality.

Read speech, short utterances, corpus reference wording, contributor-account identity and selection on DEV limit generalization. Upstream foundation-model pretraining membership remains unaudited; our split/hash controls establish separation from our own fitting/selection only. No conclusion about all Portuguese dialects follows from this English evaluation.

Attempt 1 stopped before output because exact dictionary equality rejected two legitimate frozen lineage fields. Its [preserved receipt](../infrastructure/english-final-render-attempt1.json) and [successful-render QA](../infrastructure/english-final-render-qa.json) distinguish that renderer compatibility issue from unchanged scientific reports, policies, custody and metrics.
