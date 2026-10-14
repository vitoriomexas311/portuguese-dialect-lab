# Verified NATIONAL end-to-end policy

`ptdialect.composite_pipeline` provides the metadata adapter and checked entry point. The actual [NATIONAL policy](../../results/pipelines/national.v1/policy.json) and its 34 copied/derived evidence files were exported in commit `8ee32ea`; strict verification succeeded. Export and verification loaded no neural model or reserved English references. A separately allocated real [65-second functional check](../../results/functional-pipeline/README.md) then completed all three audio chunks through Portuguese ASR and OPUS English translation, with actual native Metal evidence and clean process completion. Its unlabeled fixture provides functional evidence only; accuracy was not evaluated.

The export preserves the DEV-selected route and OPUS English mechanism. **The route worsened held-out Portuguese ASR** relative to global Whisper; see the [measured comparison](../../results/asr-final/README.md). The policy's `validated` conditioning flag denotes its actual DEV evidence and frozen behavior, not a demonstrated held-out improvement or production recommendation. No held-out result changes this export's selection.

```mermaid
flowchart TD
    audio[Portuguese audio] --> prefix[First nonsilent window of at most 10 seconds]
    prefix --> encoders[Frozen XLS-R, WavLM, Whisper-small and Qwen audio features]
    encoders --> detector[D38 equal probability fusion and stored calibration]
    detector --> decision[Closed-set BR/PT decision or abstention]
    audio --> chunks[Consecutive audio chunks of at most 30 seconds]
    decision --> route[One fixed ASR route for the full recording]
    chunks --> route
    route -->|Accepted BR| parakeet[Parakeet 0.6B v3]
    route -->|Accepted PT or abstention| whisper[Whisper large-v3]
    parakeet --> portuguese[Portuguese chunk transcripts]
    whisper --> portuguese
    portuguese --> opus[OPUS ROMANCE to English]
    opus --> english[English chunk translations]
```

These are trained variety labels, not verified speaker nationality. Segment boundaries cover the recording; they do not provide word alignment. Model components execute serially and retain separate license terms.

## Required actual evidence

Export takes the committed actual NATIONAL Portuguese-ASR DEV policy freeze and the committed actual English DEV selection. It accepts the existing generic sealed-English selection when the NATIONAL ASR winner is generic, or the separate conditional-English selection when the winner uses predicted prompting/routing. It runs the existing selection gates in metadata-only mode; it never calls their TEST readers or uses held-out scores to pick behavior.

The NATIONAL ASR plan must be the BR/PT78-clip DEV comparison. The chosen detector is fixed to the already selected canonical D38 seed42/10-second artifact:

`0e786eb7d5dd8a28301798e0797a01e17b8e1317fd8f6debc5040aee8af69099`

Its actual committed detector report, stored full DEV calibration identity and local artifact bytes must match the ASR policy's detector binding. The detector's test report is used for artifact/provenance identity; no detector test score enters ASR or English selection. No alternate artifact is accepted by the checked inference command.

Generic English requires all three actual DEV reports from the NATIONAL recipe factory, with the exact chosen global-ASR candidate and factory audit binding this same ASR freeze. Conditional English requires all three actual same-policy DEV reports, exact conditional runtime/policy snapshots and the predeclared NATIONAL comparison. It cannot substitute a generic cascade score for conditioned/routed audio. Both branches retain OPUS, MLX Qwen4B and direct-ST with the best NATIONAL generic-ASR Whisper, with the actual English winner chosen on DEV only.

## Exported behavior and evidence

The resulting `policy.json` uses the existing `schema_version: 1` pipeline API. Generic has `validated: false`. Predicted routing maps each supported detector label to its frozen candidate. Predicted prompting maps supported labels to the chosen Whisper plus their fixed prompt text. Unknown/abstained predictions retain the global generic candidate without a prompt. English is exactly the mechanism selected by actual matching DEV evidence.

The policy directory contains copied, byte-identical committed public metadata under `evidence/sources/`, recursively following public config/result SHA bindings. Private `.artifacts/` files, audio, models, reference manifests and predictions are not copied. Each copy records its original repository path and SHA256. The policy's `validation_evidence` points to two relative files beneath the same directory, as required by `pipeline_policy.load_policy`.

The Portuguese ASR freeze has no `status` field and cannot directly satisfy that API. A clearly marked derived wrapper exposes `status: completed`, `split: dev` and the exact already verified DEV policy metric. The English wrapper copies the actual selected human-reference DEV50 metric unchanged. These wrappers represent verified existing evidence; they do not invent a run or new quality measurement. Verification reconstructs their expected contents from original committed sources, so changing wrapper metrics and rehashing the policy still fails.

Portable metadata paths let the existing loader read a relocated policy directory. Full strict verification still needs the original repository metadata, pinned sources/runtimes and privately retained local artifacts. This is evidence portability, not redistribution of private models/audio or a standalone executable package.

## Reproduction commands

Use the actual NATIONAL ASR freeze and matching English DEV selection from the execution cookbook. All three source selections/recipes/reports must already be committed. Export does file/runtime metadata checks and starts no neural process. The example export already exists; reproduction must use a fresh output-directory version without overwriting evidence:

```sh
# Use the main installed editable .venv; no PYTHONPATH/PYTHONHOME injection.
.venv/bin/python -m ptdialect.composite_pipeline export \
  results/asr-conditioning/national-policy.v2.json \
  results/conditional-english/selection.v3.json \
  results/pipelines/national.v1
```

Commit the new policy and exact evidence directory before verification or inference. Use explicit owned paths so unrelated staged changes are preserved.

```sh
.venv/bin/python -m ptdialect.composite_pipeline verify \
  results/pipelines/national.v1/policy.json
```

Public `export`, `verify`, `infer` and context-building APIs clear inherited `PYTHONPATH`/`PYTHONHOME` during their scoped metadata/child-interpreter work and restore the caller environment afterward. The helper source SHA is included in export provenance. This prevents generated editable-project metadata from changing the frozen isolated runtime descriptor; it does not change/remove project metadata, package versions or model backend source. Launch from the main already-installed editable .venv.

`verify` requires unchanged committed policy/evidence bytes, current bound source hashes and runtimes, original actual-DEV selections, the canonical detector SHA and exact derived deployment behavior. It also validates the result with the existing `pipeline_policy.load_policy`. It does not load joblib/neural models, decode audio or open English TEST references.

After obtaining the sole model allocation, the concrete end-to-end entry point is:

```sh
.venv/bin/python -m ptdialect.composite_pipeline infer \
  results/pipelines/national.v1/policy.json \
  /ABSOLUTE/LOCAL/AUDIO.wav \
  --output .artifacts/inference/actual-long-audio.json --allocated-model
```

The wrapper repeats full verification, checks the artifact bytes again and calls the unchanged `inference.run` using the **stored** detector. Callers supply audio/output, not another detector, threshold, translator or ASR override. Existing inference detects a non-silent prefix of at most10 seconds, then processes the entire recording in consecutive chunks of at most30 seconds. ASR exits before English translation; the selected native/Qwen/OPUS/MLX adapters preserve their existing model lifecycle rules. A successful output must report the same actual detector SHA and is augmented with the verified composite/source identities.

Root's allocated-stage watchdog should supervise the real command, for example:

```sh
.venv/bin/python scripts/run_allocated_stage.py --name national-long-audio-qa --seconds 1800 -- \
  .venv/bin/python -m ptdialect.composite_pipeline infer \
  results/pipelines/national.v1/policy.json /ABSOLUTE/LOCAL/AUDIO.wav \
  --output .artifacts/inference/actual-long-audio.json --allocated-model
```

This API is separate from the older manual `ptdialect.cli infer`, whose underlying policy loader does not enforce a caller's detector against the composite. Use the checked wrapper for this frozen final pipeline. File locks and allocation flags do not create whole-machine exclusivity or OS hard resource limits.

## Scope and controls

The composite covers trained NATIONAL BR/PT categories only. It does not validate regional English policies,30 distinct dialects, reliable rejection of every unsupported dialect, mixed-dialect long files or word-level timestamps. One initial detector decision selects the route for the full recording. The completed [continuous 65-second QA recording](../../results/functional-pipeline/README.md) demonstrates complete chunk coverage and actual execution; it cannot establish dialect, ASR or translation accuracy. Its inner inference clock and outer supervised composite clock are reported separately there.

Nine model-free controls pass, including poisoned Python path/home restoration around public export/verify/infer: existing-loader compatibility, relocated relative evidence, exact source-copy SHA, reconstruction against forged wrapper metrics, generic/conditional evidence mismatch, TEST-report rejection, global unknown fallback, missing allocation/exact detector enforcement and a mocked65-second full-coverage call into unchanged inference. No real quality result is claimed from these fixtures.
