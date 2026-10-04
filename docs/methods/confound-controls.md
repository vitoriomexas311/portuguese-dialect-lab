# Confound diagnostics and matched development baselines

These controls ask whether trivial prior information, recording conditions or the supplied reading prompts can predict the benchmark's labels. They do not prove which cues a speech model uses. They are excluded from the D01–D30 detector count and supplemental detector count, including the reference-text diagnostic: it consumes oracle information unavailable to the deployed audio pipeline.

## Fixed cohort and isolation

Run `python -m ptdialect.controls` from the integrated, committed project. Defaults use `.artifacts/data/benchmark.jsonl`, frozen eligibility in `results/data/benchmark.json`, and seed 42. For each primary label, use the runner's `balanced_subset` to select up to 150 training and 50 development clips, with sampling seed 42. Apply `labeled_pool_split` at fraction 0.8 and seed 42 to training rows and fit controls on its labeled portion only. The excluded pool is recorded, not secretly added to diagnostic training.

The run stores portable `benchmark_identity`, manifest/training/evaluation digests, class order, clip/speaker counts, source-code commit, sampling settings, annotation provenance, seed and timings. These identities and digests must agree with the matched detector comparison before interpreting score differences. A different detector training seed or cohort requires a corresponding control run, rather than comparing unrelated subsets.

Manifest test metadata is used only for structural speaker/session/hash isolation and portable manifest identity. No test audio path is opened, test transcript analyzed for a diagnostic, or test annotation used in a fit or score. All reported control metrics use held-out development speakers. No raw audio, reference transcript, fitted vocabulary, absolute audio path or individual speaker identity is written to results. The official run must start only after its code commit is integrated; synthetic contract tests are separate from measured control evidence.

### Explicit exploratory track

`--allow-exploratory` uses the runner's exact development eligibility rule: at least two supplied speaker groups in training and two in development per label. This flag is required; the primary/default selection still uses frozen primary evidence. Exploratory eligibility does not lower or satisfy the primary gate of twenty groups, five dev/five test groups and ten usable minutes. Supplied contributor keys remain grouping proxies rather than verified real identities.

The five-region diagnostic uses the frozen regional manifest, up to 150 training/50 development clips **per label** selected with seed 42, then the same 0.8 group mask with seed 42. No pool clip enters fitting, no test clip enters audio/header/signal extraction, and the existing national control result is preserved:

```sh
python -m ptdialect.controls --manifest .artifacts/data/benchmark-regional.jsonl \
  --output-dir results/controls-regional --allow-exploratory --seed 42
```

Set BLAS/OpenMP thread limits to one for this cheap diagnostic allocation. No neural feature/model is required. Oracle transcript scores remain nondeployable diagnostics and do not count as tested detectors.

## Controls

| Control | Training information | Development inference input | Interpretation |
|---|---|---|---|
| Majority | Speaker-weighted training label frequency | None | Reference floor for predicting only the most frequent training variety |
| Stratified random | Same training prior and fixed RNG seed | None | Random label draws according to that prior; report the chosen draw plus variability across 20 RNG seeds |
| Constant probabilistic prior | Same training label frequency | None | Same argmax as majority but exposes different Brier/calibration behavior |
| Header nuisance | Train-fitted standardized numeric features, categorical one-hot encoding and logistic head | Audio duration capped at 10 seconds, sample rate, channels, codec subtype and container format | Detects predictability associated with recording/prompt-length metadata |
| Header plus signal nuisance | Same pipeline plus lightweight signal summaries | At most first 10 seconds: RMS, mean absolute amplitude, peak amplitude, zero-crossing rate and clipping fraction | Tests a larger set of recording/energy cues, without a speech encoder |
| **ORACLE reference text** | Train-only character 2–5-gram TF-IDF and logistic head | Ground-truth Portuguese reference transcript | Diagnostic of prompt/content/style predictability; prohibited as detector inference input |

Numeric scalers, imputers, categorical vocabularies and TF-IDF vocabularies fit training rows only. Metadata models receive neither filenames/path components, source names, country/region strings, speaker IDs, reference text nor label-provenance strings. Paths are used only to read the permitted audio header/signal. Speaker identity contributes evaluation/training-prior weights, never classifier input. Logistic heads use balanced class weights and bounded optimizer iterations.

The oracle diagnostic blocks if any matched training/development reference is unavailable. It must not silently drop hard clips or substitute ASR hypotheses and preserve the same name. No reference text enters the ordinary speech feature extractor; D21/D22/D25/D26 continue to require actual machine-ASR hypotheses. Exact normalized prompt overlap is reported as aggregate counts using NFKC normalization, casefolding and whitespace collapse, with no original strings exported.

The randomization summary is variation over random predictions on one fixed dataset, **not** a confidence interval over independent speakers or a claim about population uncertainty. Metrics for every control use the shared speaker-weighted detection metric implementation. A high majority accuracy with low macro-F1 demonstrates why accuracy alone is an insufficient ranking criterion.

## How to interpret results

A strong metadata classifier flags that the benchmark can be solved partly from nonsemantic recording features or duration differences. Header fields such as sample rate and codec can encode collection conditions; duration can also reflect prompt length and speaking rate. Signal energy and zero-crossing summaries may contain legitimate prosody as well as speaker/channel effects. Consequently, even high nuisance-control accuracy cannot prove that a particular speech encoder exploits an invalid shortcut.

A strong oracle transcript classifier shows that text supplied with the recordings predicts variety labels. This can reflect orthography, lexical variation, prompt selection, topic or source annotation conventions. It does not establish that an audio model ignores pronunciation. If exact prompt overlap occurs across partitions, report it and consider a later prompt-disjoint challenge rather than changing the frozen test after inspecting results.

Weak controls also cannot establish that confounds are absent: linear heads may miss nonlinear cues, a measured metadata field may be constant while an unmeasured channel differs, and speaker self-report can remain imperfect. A convincing follow-up uses additional independent sources with each target variety represented in multiple recording conditions. Source-domain adversarial training cannot repair an unidentifiable design when source and class are perfectly aligned.

The present primary benchmark targets two coarse national varieties using anonymous Common Voice contributor accounts. It does not validate regional dialect coverage, thirty labels, actual speaker identity, spontaneous conversation, accent changes over time, or mixed-dialect speech. [Kuparinen's speaker-bias study](https://aclanthology.org/2026.vardial-1.3/) supports keeping speakers independent; [Fischbach et al.'s confusion analysis](https://aclanthology.org/2026.dialres-1.9/) supports interpreting confusion alongside speaker diversity and linguistic overlap. Neither paper proves this dataset is unbiased.

## Active-learning controls

The maintained acquisition path receives only speaker/duration metadata for budget allocation. Whole retained speaker groups are queried together and charged once, preventing repeated clips from being counted as independent dialect-label purchases. Oracle labels remain confined to the simulation runner and become available to the classifier only after selection. Classification is evaluated on development speakers outside the acquisition pool.

`tests/test_active_controls.py` uses restricted metadata mappings that fail on forbidden field access. Its tests check complete group revelation, indivisible budget accounting, no purchases when groups exceed the budget, empty budgets, valid acquisition order across all six strategies, inference-reference sanitization, speaker-prior invariance, random-seed reproducibility, reference-overlap aggregation without text export, header/signal extraction using only the audio path, and explicit exploratory opt-in while preserving partition/group isolation and portable identity. These are lightweight structural/numerical controls, not evidence of active-learning gains or Portuguese accuracy.

The tests passed on 2026-12-01 against the integrated active-learning implementation. Actual diagnostic measurements, once authorized and run from integrated code, belong under `results/controls/` and must be interpreted with their matching cohort digests and recorded code commit.
