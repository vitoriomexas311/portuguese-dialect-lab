# Next allocated execution sequence

This is a source-prepared command reference. None of the model, selection, map, recipe, reference-evaluation or test commands below ran while preparing this document. Run in the main research checkout on its isolated `codex/` branch. The coordinator grants the sole model slot; file locks and sequential functions do not establish whole-machine exclusivity. Keep model/audio/private predictions under ignored `.artifacts/`. Commit the exact new metadata files after every stage, preserving unrelated staged changes. Existing executed configurations and failed attempts remain immutable.

```sh
# Use the main already-installed editable .venv; do not inject project src.
# Launch wrappers remove inherited PYTHONPATH/PYTHONHOME for isolated workers.
PT_PY=.venv/bin/python
```

## Native then Qwen baselines

Native v3 references unchanged ASR v2 and the repaired watchdog. First run its training infrastructure probe; after the process exits, checks and granular commit, resume all remaining generic jobs:

```sh
$PT_PY -m ptdialect.native_campaign run configs/native-campaign.v3.json native-dev-003 --max-stages 1
$PT_PY -m ptdialect.native_campaign run configs/native-campaign.v3.json native-dev-003 --max-stages 9
```

Prepare the Qwen config **in the main checkout**, not a worker tree. Preparation describes the isolated runtime and hashes staged assets only. Commit the resulting config before execution. The worker-prepared config is not the root configuration. Then smoke and resume:

```sh
$PT_PY -m ptdialect.qwen_asr_campaign prepare configs/qwen-asr-campaign.v2.json
# Commit the new exact config before either run.
$PT_PY -m ptdialect.qwen_asr_campaign run configs/qwen-asr-campaign.v2.json qwen-dev-002 \
  --max-stages 1 --allocated-model --allocation-tag coordinator-qwen-smoke
$PT_PY -m ptdialect.qwen_asr_campaign run configs/qwen-asr-campaign.v2.json qwen-dev-002 \
  --max-stages 3 --allocated-model --allocation-tag coordinator-qwen-dev
```

The executed v1 launcher stopped before model/audio at a strict metadata preflight: inherited project-source `PYTHONPATH` exposed generated editable-project egg-info to the otherwise frozen isolated descriptor. The v1 failure/diagnosis and generated metadata remain preserved. The v2 launcher removes inherited `PYTHONPATH`/`PYTHONHOME` for metadata discovery and child execution; all original23 package descriptors, model/runtime source SHA, weights, decoder and cohorts remain exactly the same. It is not another model or method. Use fresh campaign `qwen-dev-002`, and retain successful native `native-dev-003` unchanged.

Qwen order is two longest eligible NATIONAL training clips, NATIONAL DEV78, then fine-region DEV142; both DEV cohorts use3–10 second files and cap50/category. Each attempt has fresh private outputs and a persistent `.artifacts/qwen-asr-campaigns/ID/state.json`. Smoke is unscored. Complete actual Metal/runtime/IDs/order/counts are required; genuine empty/capped text is retained. Smoke outer deadline is360 seconds versus existing inner300. Each DEV outer deadline is1900 seconds (31m40s), earlier than the unchanged inner2700 seconds. Observed process-tree RSS abort is10GiB; these are supervisory limits, not OS isolation or measured throughput. Every attempt and actual ASR report is committed before another starts. Failure stops the queue. After inspection, explicit `--retry-failed` creates a new attempt; interrupted controllers first require metadata-only `recover CONFIG ID`. Live descendants prevent recovery. No automatic checkpoint overwrite or fallback changes the model/runtime.

## Accepted report discovery and matched DEV plans

`asr_evidence_index` follows only accepted, committed campaign-stage events, verifies committed generic DEV reports and rejects missing or duplicate candidates. It cannot choose an attractive repeat by WER. Use the **actual** campaign IDs if different from these examples. `--prepare-plan` computes selection only once all five actual reports exist; it verifies their exact predictions/cohort/Metal identities through the conditioning controller.

```sh
$PT_PY -m ptdialect.asr_evidence_index --cohort national \
  --native-campaign native-dev-003 --qwen-campaign qwen-dev-002 \
  --prepare-plan results/asr-conditioning/national-plan.v2.json
$PT_PY -m ptdialect.asr_evidence_index --cohort fine5 \
  --native-campaign native-dev-003 --qwen-campaign qwen-dev-002 \
  --prepare-plan results/asr-conditioning/fine5-plan.v2.json
```

Omit `--prepare-plan` to print the exact five report paths without creating a selection. The active conditioning plans use v2. The original v1 plans remain historical evidence; v2 corrects only the calibration consumer's reconstruction of a descriptive scope field. All generic evidence, model choices, routes, cohorts and runtime identities were verified unchanged. Commit actual plans before detector binding. Global ASR and best Whisper are selected separately by the predeclared macro normalized WER and lexical exact-tie rule; the best Whisper supplies prompt diagnostics even if the global winner is Qwen/Parakeet.

## NATIONAL detector binding, map and diagnostics

The NATIONAL commands below bind the actual validation-chosen deployment selection and its completed **chosen method, seed 42, 10 s** report. Future campaigns must bind their own committed choices without ranking test results. Do not choose a detector using its test score. For a training-only augmentation winner, point `--training-manifest` at that actual augmented manifest while keeping the original canonical manifest; DEV/TEST identity and stored full calibration-ID/speaker digests must match. Current NATIONAL calibration is114 DEV clips, distinct from78 short ASR DEV clips.

```sh
PT_NPLAN=results/asr-conditioning/national-plan.v2.json
PT_BIND=results/asr-conditioning/national-detector.v2.json
PT_MAP=results/asr-conditioning/national-map.v2.json
PT_POLICY=results/asr-conditioning/national-policy.v2.json

$PT_PY -m ptdialect.asr_conditioning_controller bind-detector \
  --plan-file "$PT_NPLAN" --selection-file results/full-label/d1ce61daf2303fc5/deployment-test-budget-1.0.json \
  --detector-report results/experiments/D38/D38-test-s42-20261201T223324288340+0000.json \
  --canonical-manifest .artifacts/data/benchmark.jsonl \
  --training-manifest .artifacts/data/benchmark.jsonl --output "$PT_BIND"
# Commit binding, then use the sole model slot.
$PT_PY -m ptdialect.asr_conditioning_controller map --binding-file "$PT_BIND" \
  --output .artifacts/asr-conditioning/national-decisions.v2.json --evidence-output "$PT_MAP" --allocated-model
# Commit map evidence before the prompt jobs.
$PT_PY -m ptdialect.asr_conditioning_controller prompt --plan-file "$PT_NPLAN" --map-evidence "$PT_MAP" \
  --condition predicted --output results/asr-conditioning/national-predicted.v2.json --allocated-model
$PT_PY -m ptdialect.asr_conditioning_controller prompt --plan-file "$PT_NPLAN" --map-evidence "$PT_MAP" \
  --condition oracle --output results/asr-conditioning/national-oracle.v2.json --allocated-model
$PT_PY -m ptdialect.asr_conditioning_controller prompt --plan-file "$PT_NPLAN" --map-evidence "$PT_MAP" \
  --condition wrong --output results/asr-conditioning/national-wrong.v2.json --allocated-model
# Commit each actual report/envelope after its process ends. Replay loads no model.
$PT_PY -m ptdialect.asr_conditioning_controller replay --plan-file "$PT_NPLAN" --map-evidence "$PT_MAP" \
  --output results/asr-conditioning/national-routing.v2.json
# Commit all actual evidence before freezing the Portuguese ASR policy.
$PT_PY -m ptdialect.asr_conditioning_controller freeze --plan-file "$PT_NPLAN" --map-evidence "$PT_MAP" \
  --predicted-prompt-job results/asr-conditioning/national-predicted.v2.json \
  --routing-evidence results/asr-conditioning/national-routing.v2.json --output "$PT_POLICY"
```

Oracle and cyclic-wrong are DEV-only reference-assisted controls and never eligible to select deployment. Predicted unknowns use the global model; the prompt policy recomposes global unknown outputs even if the prompt model differs. Text/phone detector feature winners explicitly block this controller until a real provisional generator adapter is provided; references/G2P are never substituted. Fine-region diagnostics use the same sequence with fine5 plan/prompt/benchmark files and their own chosen detector; their policy is exploratory and cannot compete for English upstream.

## Actual held-out Portuguese ASR

Commit the actual DEV policy first. This new additive runner executes that policy on the fixed original3–10s TEST cohort (cap10000, seed42), plus a real global generic baseline. It does not reuse DEV replay as TEST evidence, and cannot refit detector temperature/threshold or change routes. Generic policy outputs are identical to the baseline and are reused. Predictions remain private with public SHA bindings; paired speaker comparison is exactly1000 seed42 resamples.

```sh
$PT_PY -m ptdialect.policy_evaluation prepare-asr-test "$PT_POLICY" results/asr-conditioning/national-test-plan.v2.json
# Commit the exact test plan before decoding.
$PT_PY -m ptdialect.policy_evaluation asr-test results/asr-conditioning/national-test-plan.v2.json \
  results/asr-conditioning/national-test.v2.json --allocated-model
```

Root's additive outer stage wrapper can supervise each allocated scientific command, for example `python scripts/run_allocated_stage.py --name national-asr-test --seconds 1800 -- .venv/bin/python -m ptdialect.policy_evaluation asr-test ... --allocated-model`. It writes private logs and commits resource metadata only; commit the scientific child's actual report separately. The20/30-minute outer deadline must be chosen before the run. Within-policy backend groups are serial and validate actual native/MLX Metal proof; a wrapper/allocation remains necessary for whole-process resource control.

## Three English recipes from the actual NATIONAL policy

The factory reads the actual NATIONAL generic plan and actual policy freeze. `specs` obtains typed MLX MT pins from **metadata-only** `MLXTranslationAdapter.identity`, closes it, uses the fixed OPUS revision, and takes direct-ST from the already chosen NATIONAL best Whisper. It never resolves English winners or loads neural weights. Commit specs and their preparation audit, then create and commit recipes:

```sh
$PT_PY -m ptdialect.english_recipe_factory specs "$PT_NPLAN" configs/english-national-specs.v3
# Commit exactly this new directory before recipes.
$PT_PY -m ptdialect.english_recipe_factory recipes "$PT_NPLAN" "$PT_POLICY" \
  configs/english-national-specs.v3 configs/english-national-recipes.v3
```

`recipes/preparation.json` records whether to use the existing generic `sealed_english` controller or the separate conditional `policy_evaluation` controller. Both branches preserve the predeclared [NATIONAL three-mechanism protocol](../../configs/english-comparison-protocol.v1.json). Direct ST still requires the Portuguese transcript separately because this is a dual-output pipeline, not a direct-ST-only latency comparison.

### If NATIONAL policy selects generic

Use the unchanged generic bridge. Commit each actual DEV report. Freeze all three actual candidates with all three as explicit TEST comparators, then commit that selection before TEST:

```sh
$PT_PY -m ptdialect.sealed_english dev configs/english-national-recipes.v3/opus.json results/english-dev/opus.v1.json
$PT_PY -m ptdialect.sealed_english dev configs/english-national-recipes.v3/mlx.json results/english-dev/mlx.v1.json
$PT_PY -m ptdialect.sealed_english dev configs/english-national-recipes.v3/direct.json results/english-dev/direct.v1.json
$PT_PY -m ptdialect.sealed_english freeze results/english-dev/opus.v1.json results/english-dev/mlx.v1.json \
  results/english-dev/direct.v1.json --output results/english-selection.v1.json \
  --baseline-reports results/english-dev/opus.v1.json results/english-dev/mlx.v1.json results/english-dev/direct.v1.json
$PT_PY -m ptdialect.sealed_english test results/english-selection.v1.json results/english-test/all100.v1.json
```

### If NATIONAL policy selects predicted prompting/routing

Generic English scores cannot validate this branch. Prepare and commit the three-recipe conditional comparison; its printed/stored recipe IDs are hashes of each canonical English mechanism. Inspect `recipes` keys in the comparison JSON and substitute the three matching IDs below; these are identities, not scores.

```sh
$PT_PY -m ptdialect.policy_evaluation prepare-english-plan configs/english-national-recipes.v3/opus.json \
  configs/english-national-recipes.v3/mlx.json configs/english-national-recipes.v3/direct.json \
  --output results/conditional-english/comparison.v3.json
# Commit comparison. First decode actual conditional Portuguese once with OPUS.
$PT_PY -m ptdialect.policy_evaluation english-dev results/conditional-english/comparison.v3.json OPUS_RECIPE_ID \
  results/conditional-english/opus-dev.v3.json --allocated-model
# Commit the actual OPUS DEV report before ASR reuse in the next two jobs.
$PT_PY -m ptdialect.policy_evaluation english-dev results/conditional-english/comparison.v3.json MLX_RECIPE_ID \
  results/conditional-english/mlx-dev.v3.json --allocated-model --reuse-asr-from results/conditional-english/opus-dev.v3.json
$PT_PY -m ptdialect.policy_evaluation english-dev results/conditional-english/comparison.v3.json DIRECT_RECIPE_ID \
  results/conditional-english/direct-dev.v3.json --allocated-model --reuse-asr-from results/conditional-english/opus-dev.v3.json
# Commit all three reports. All methods must finish; no subset freeze is allowed.
$PT_PY -m ptdialect.policy_evaluation freeze-english results/conditional-english/comparison.v3.json \
  results/conditional-english/opus-dev.v3.json results/conditional-english/mlx-dev.v3.json \
  results/conditional-english/direct-dev.v3.json --output results/conditional-english/selection.v3.json
# Commit selection before the100 reserved references may be opened.
$PT_PY -m ptdialect.policy_evaluation english-test results/conditional-english/selection.v3.json \
  results/conditional-english/all100.v3.json --allocated-model
```

Machine-ASR reuse requires the exact committed same-policy/cohort/source execution and ordered machine-only text bytes; it does not use human strings. Conditional tie cost is `selection_wall_seconds`: the same actually observed Portuguese-ASR wall plus each actual English-stage wall. Invocation wall is reported separately, so a cache hit cannot win an exact metric tie. The full100 TEST branch runs the actual selected conditional policy once, then all three frozen English mechanisms serially. MLX MT preserves two fixed50-item batches. Empty/EOS-empty/capped hypotheses remain scored; structural or partial failure prevents any accepted whole-cohort quality. Public reports explicitly bind private output SHA, observed cohort/reference counts and actual source/runtime versions. The source/custody/actual-DEV gate runs before the full150 study file or any reserved reference is opened. No TEST score can reselect ASR, English, routes, prompts or calibration.

The conditional English v1 OPUS attempt failed before quality scoring on an offline metadata lookup. The immutable-revision loader fix and unchanged v2 recipe/custody transition are recorded in [the prospective transition](../../results/conditional-english/offline-loader-transition.v2.json). Use fresh output versions for reproduction; existing evidence is immutable.

The MLX v2 attempt failed before neural loading because the pinned tokenizer defaulted to a dictionary. The v3 comparison binds the explicit flat-list request, the same actual token IDs and a versioned MLX experiment. [Transition checks](../../results/conditional-english/tokenizer-container-transition.v3.json) and the [two-string functional generation record](../../results/infrastructure/mlx-mt-flat-token-generation-smoke.v2.json) preserve the distinction between runtime verification and benchmark quality.
