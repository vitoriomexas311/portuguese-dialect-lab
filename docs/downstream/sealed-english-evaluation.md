# Actual-DEV selection before the all 100 English test

This protocol is implemented but **unrun**. No actual DEV English winner, pipeline freeze, sealed reference access, audio decode or neural evaluation is created by this preparation. Controls use synthetic references/metadata and mocked batch predictors. The committed custodian aggregate supplies source identities without exposing the English reference strings to the selection factory.

`ptdialect.sealed_english` is separate from the pinned native, Qwen-ASR and MLX-MT implementations. Its shared `english_batch_runtime` uses those existing batch APIs and selected-runtime typed pins. It does not modify their source, decoding, calibration or factory registration.

## Future DEV 50 bridge

Commit each generic candidate recipe **before** allocating/running its models. A recipe declares the already chosen global Portuguese ASR candidate, `prompt: null`, no dialect routes/prompts, and exactly one English mechanism:

- `text_mt`: OPUS name/model ID and immutable 40-character checkpoint revision.
- `mlx_text_mt`: the selected instruction-MT model ID and complete typed model/files/runtime/source pins.
- `direct_speech`: selected non-turbo whisper.cpp translation candidate, immutable model/source pins and actual binary/library identity.

Global ASR may be pinned native Whisper/Parakeet or the selected Qwen-ASR Metal runtime. Wheel/tree SHA256 values are 64-character source identities; they are never invented 40-character Git revisions. Metadata preflight checks actual model/build identities. Qwen asset digests and its live runtime descriptor are verified. Instruction-MT additionally checks all installed isolated wheel RECORD contents via a stdlib-only interpreter job before reference access or neural loading. OPUS binds its checkpoint revision, main-runtime versions and decoder source; its actual loaded identity is checked after ASR exits.

The future bridge command is:

```sh
PYTHONPATH=src .venv/bin/python -m ptdialect.sealed_english dev COMMITTED_CANDIDATE_RECIPE.json results/english-dev/FRESH_RUN.json
```

It opens only the exact hash-verified custodian DEV 50 view. Parent references/provenance remain available for scoring while speech adapters receive only paths or `{id,path,duration}` audio records; MT receives only machine ASR strings. This also bridges Qwen's ASR output to English scoring without changing its dev-only study implementation. The normalized report records actual recipe/runtime/source/version/cohort identities and human-reference chrF++/BLEU, Portuguese ASR metrics, raw timing scopes and empty/cap metadata. A failed or incomplete stage produces no complete-cohort quality result.

## Reference-blind selection factory

After actual DEV runs and their commits, invoke:

```sh
PYTHONPATH=src .venv/bin/python -m ptdialect.sealed_english freeze results/english-dev/REPORT_A.json results/english-dev/REPORT_B.json --output results/english-selection.json --baseline-reports results/english-dev/REPORT_A.json
```

This reads **committed actual DEV report metadata and committed custodian aggregates only**. It never opens the DEV or full 150 reference manifests. Reports must be completed, measured, human-reference 50 DEV records, with the same source/version/cohort identity and exact already chosen global ASR/runtime. Select upstream global ASR first; do not confound an English-method comparison by silently changing its Portuguese predictor. Duplicate reports for one recipe are rejected rather than choosing an attractive repeat.

Selection follows the previously declared rule: maximize DEV chrF++, then SacreBLEU, then lower observed wall time only on exact metric ties. Predeclared comparator report paths must come from that same actual DEV comparison. The frozen record includes the selected recipe, explicit comparator recipes, all source/runtime/metric identities, source-file SHA and custody/cohort digests. It is compatible with the selected generic pipeline policy shape, but creating this implementation does not select/register a real runtime. **Commit the resulting selection before test invocation**; an uncommitted or edited freeze is rejected.

## Sealed opening and exact cohort

The evaluator first verifies the committed actual-DEV selection, its winner rule and unchanged DEV reports, source/metric/runtime pins, generic prompt-NONE policy, exact comparator set and unchanged committed custody metadata. The top-level selected policy must equal the recipe actually evaluated on DEV. Any drift fails before opening/hashing the full study file or test audio.

The custody audit binds:

- Full 150 study bytes: `c09669e3ae8e68059058d89d86b2ad8a81266f7def761fd4e1b8c26ceecdaf0c`.
- Full benchmark identity: `fbd92f0ce24271cf1b8ebaf68a8e1005511895c405644843406dde162b40b3f2`.
- Full reference/provenance study identity: `891d26efb763c97b9d6637e3348b47dd9b70bd349cf0fb50d1fb7fa3911c0a96`.
- All100 TEST sorted-ID digest: `cd9352452b66444e984202e5c29888c4ef4b4ec176ef2ae6257da3211734ea1f`.
- Ordered `balanced_subset(TEST,10000,seed 42)` digest: `c1d3525e4c7d1e41d3d396c835c2c8a0fe4e38cf621197f153bb1526d8893ed3`.

Only after the gate succeeds does the evaluator record a test-opening event and read/hash/parse the full study file. It verifies full benchmark/reference identities, all 100 TEST rows/100 contributors, all Portuguese/English/provenance fields, split disjointness, exact ordered/sorted membership and the whole-file 3–10 second condition. The actual frozen duration range is 3.029625–9.269625 seconds. `maximum_per_label=10000` retains every TEST row. Out-of-range/missing/changed rows are errors, never silently filtered to improve a score. Actual audio checksums and header durations are verified before decoding.

```sh
PYTHONPATH=src .venv/bin/python -m ptdialect.sealed_english test results/english-selection.json results/english-test/FRESH_TEST.json
```

This command is for a later explicitly allocated test, not this static task. The record's `sealed_test_opened: false` describes its pre-test creation; subsequent test attempts live in separate immutable evidence and do not rewrite the freeze. These procedural/code guards do not make the local files technically unreadable by other programs.

## Batched runtime and data boundary

The selected global ASR runs once over all 100 audio files. Native CPP/NeMo use one batch context; Qwen uses one fresh guarded `transcribe_batch` job with sanitized audio records. Complete counts/order, current full identities and actual Metal worker proof are required. No English reference, Portuguese reference, dialect label or prompt map crosses the speech boundary.

ASR exits before translation. OPUS loads once and translates the 100 machine strings serially at its immutable revision. MLX MT uses **two fixed 50-item batches**, recording both worker batches and actual model loads (normally two; an all-empty source batch loads none). This preserves its validated 50-item API, greedy 256-token rule, 1024-input-token cap and fresh per-item chat/KV. Direct non-turbo speech translation uses its selected native batch after global ASR exits. This evaluates the user pipeline's Portuguese transcript plus English mechanism; batching timings are not 100-cold-load deployment latency claims.

Genuine empty ASR/English hypotheses remain in scoring. Empty ASR input returns empty English without a request for invented input. EOS-empty and token-capped instruction outputs are retained/countable, with natural-stop/cap metadata; they are not retried, repaired with references or dropped. The text-only OPUS API does not expose per-output stopping reasons; its bounded strings are preserved and that observability limit is recorded. Structural/runtime/pin/order/missing-item failures remain incomplete jobs. No whole-cohort metric is computed until every frozen selected/comparator output list is complete; partial raw artifacts stay private.

## Scores and final-use restrictions

Report human-reference chrF++ and SacreBLEU with signatures, selected global-ASR Portuguese WER/CER, empty/cap counts, actual native/MLX memory and timings with their distinct scopes. Selected English confidence intervals use exactly 1000 speaker-cluster bootstrap resamples, seed 42. Frozen paired comparisons use exactly 1000 matched speaker-cluster resamples, seed 42, and verify identical references/cohort IDs. No CLI parameter silently changes these values. Intervals are descriptive pointwise uncertainty, not correction for DEV selection/multiple comparisons or proof of universal superiority.

Do not select models, routes, prompts, thresholds or calibration from these TEST results. Infrastructure retries must preserve the same committed recipe and failed evidence; changed pipelines need a new study rather than reuse of this seal as tuning data. This is an internal 50 DEV/100 TEST partition of original publisher test material, not the official full CoVoST benchmark split. Contributor isolation applies to this research study; no pretraining-disjointness guarantee is made.

Twenty-one model-free controls passed: seventeen new batch/seal controls plus four existing selected-runtime controls. They cover source/reference isolation, one ASR call, fixed 2×50 MT calls, actual-Metal proof, runtime drift before sealed access, actual-DEV-only selection, top-policy equivalence, full-source SHA checks, exact all 100/no filtering, partial-failure exclusion and fixed 1000-resample comparisons. No actual English candidate quality or sealed-test metric exists from this preparation.
