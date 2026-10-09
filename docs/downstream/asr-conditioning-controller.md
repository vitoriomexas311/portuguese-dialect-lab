# Controlled ASR conditioning and routing

The controller is prepared; no selection, detector map, prompt decoding, routing replay or conditional quality result was produced while implementing it. The protocol is committed in [asr-conditioning-protocol.v1.json](../../configs/asr-conditioning-protocol.v1.json). It complements the existing native baseline queue, the Qwen generic study, and [native-conditioning-template.v1.json](../../configs/native-conditioning-template.v1.json). It does not change their frozen source files.

## Measured baselines before selection

`ptdialect.asr_conditioning_controller prepare` requires all five actual generic development candidates: unquantized native Whisper small, medium and large-v3 at beam5; official Parakeet Q8; and Qwen3-ASR-0.6B. Four native runs alone cannot select a winner. Each candidate must cover the exact same canonical 3–10 second, seed42, maximum50-per-label development cohort: national78 or fine5142 clips under the current manifests. The controller checks identity, complete IDs, references and speaker groups, recomputes speaker-then-label macro normalized WER from private actual hypotheses, and verifies the recorded native/MLX Metal and runtime identities. Empty hypotheses remain scored as actual failures. A completed flag, smoke probe, missing cohort, CPU fallback or edited metric is insufficient.

The lowest primary WER chooses the global model. The lowest primary WER among the three Whisper variants separately chooses the prompt model. Exact WER ties use lexical candidate names, predeclared before quality inspection. Loading time and feature cache timing cannot choose a quality winner. Per-label routes use the corresponding speaker macro WER with the same tie rule. These decisions reuse development speakers and have adaptive selection bias.

## Detector binding and maps

`bind-detector` requires the committed validation winner, a completed canonical held-out detector test report at seed42/10 seconds, and the exact local joblib artifact hash recorded by that report. Test quality is not compared or used to select ASR. The selected method and label-budget recipe must already match the validation freeze. Joblib files must be trusted local project artifacts: loading them executes Python serialization code.

Training-only augmentation may use its actual augmented manifest, but the entire original DEV and TEST benchmark identities must match the canonical manifest. Both manifests pass speaker/recording/audio split isolation. The original training population is reconstructed using the frozen train cap, speaker-based label budget and seed42; its ordered digest must match the artifact. The stored `calibration_identity` must exactly equal the full original eligible detection DEV cohort, including ordered IDs, ordered speakers, speaker-set digest, counts and benchmark identity. National calibration therefore includes114 DEV clips rather than the shorter78-clip ASR subset; fine calibration includes142. Artifacts lacking this new explicit calibration provenance are rejected.

`map` requires a separate model allocation and committed binding. Only `id`, `path`, `duration`, `start` and `end` cross feature extraction; labels, reference transcripts, English, speaker IDs and descriptive metadata do not. It uses immutable encoder revisions, the frozen checkpoint override, source/package compatibility, stored temperature and the stored threshold. It never refits calibration. The same numerical-silence RMS gate as inference returns unknown for a silent prefix; it is not VAD. Unsupported or abstained labels use generic ASR. Confidence does not establish worldwide dialect coverage or geographic identity.

Text/phone feature winners currently fail explicitly in this map controller because a genuine reference-blind provisional decoder adapter has not been wired into it. Corpus transcripts, corpus-supplied hypotheses and G2P are never substituted. The current acoustic/SSL/Qwen encoder routes are supported. This is a declared operational limitation, not evidence that a blocked detector is worse.

## Prompt diagnostics and deployable policies

After committing the plan, binding and map evidence, run one `prompt` job per condition: predicted, oracle and wrong. Each invocation is a single serial native ASR study. Predicted maps must cover every ID; a missing prediction is an error. Oracle uses the DEV reference category; wrong uses the next category in fixed sorted order. Those two controls are diagnostics and can never win a deployment policy. Prompts are natural-language geographical accent hints for the supplied corpus categories, not model-native dialect tokens or a claim of30-way coverage. Actual prompted transcript bytes, matched metrics and complete pinned Metal runtime evidence are checked again before freezing.

`replay` chooses hypotheses already independently decoded by the five generic models. It writes private hypotheses and public metrics for generic, predicted, oracle and cyclic-wrong routing. It measures quality only; no router loading or model-switch latency is measured. Unknown categories use the global baseline. Speaker bootstrap comparisons use1000 fixed seed42 resamples and do not correct for adaptive route/model selection on the same development speakers.

`freeze` compares only generic, predicted prompting and predicted routing. It requires committed actual reports and the same map and source identities. A policy must strictly improve development primary WER over generic; generic wins exact ties, then prompting precedes routing. If the global winner is Qwen/Parakeet but the prompt candidate is Whisper, the deployable prompt candidate explicitly combines accepted prompted Whisper outputs with the global generic outputs for abstentions. The raw Whisper prompt diagnostic alone is not that policy. The selected actual development predictions remain private; the public freeze records metrics, identities and paired uncertainty.

This freeze is Portuguese-ASR-only and cannot be passed off as an English pipeline selection. A conditional or routed winner needs actual predictions from that exact policy on the CoVoST DEV50 view before English mechanism selection. Existing generic cascade/direct-speech English scores cannot validate it. Otherwise retain a generic English pipeline with that scope explicit. The sealed English100 remains unopened, and a separate committed ASR test protocol is still required after policy freeze.

## Future command sequence

These are templates for later explicit allocation, not commands executed during preparation. Use actual committed evidence paths and new output names. Repeat per cohort; do not pool national and fine labels.

```sh
export PYTHONPATH="$PWD/src"
PY=.venv/bin/python

# Only after all five generic DEV runs really exist.
$PY -m ptdialect.asr_conditioning_controller prepare \
  --manifest .artifacts/data/benchmark-regional.jsonl \
  --native-plan configs/native-asr-dev.v2.json \
  --prompt-file configs/native-prompts-fine5.v1.json \
  --evidence results/asr/ACTUAL_SMALL.json results/asr/ACTUAL_MEDIUM.json \
    results/asr/ACTUAL_LARGE.json results/asr/ACTUAL_PARAKEET.json results/asr/ACTUAL_QWEN.json \
  --output results/asr-conditioning/fine5-plan.v1.json

# Commit that plan. Later use the selected, actually tested canonical detector.
$PY -m ptdialect.asr_conditioning_controller bind-detector \
  --plan-file results/asr-conditioning/fine5-plan.v1.json \
  --selection-file results/selections/ACTUAL_FROZEN_SELECTION.json \
  --detector-report results/experiments/ACTUAL_METHOD/ACTUAL_SEED42_10S_TEST.json \
  --canonical-manifest .artifacts/data/benchmark-regional.jsonl \
  --training-manifest .artifacts/data/ACTUAL_ORIGINAL_OR_TRAIN_ONLY_AUGMENTED.jsonl \
  --output results/asr-conditioning/fine5-detector-binding.v1.json

# Commit binding. Obtain the sole model slot, then generate one audio-only map.
$PY -m ptdialect.asr_conditioning_controller map \
  --binding-file results/asr-conditioning/fine5-detector-binding.v1.json \
  --output .artifacts/asr-conditioning/fine5-predictions.v1.json \
  --evidence-output results/asr-conditioning/fine5-map.v1.json --allocated-model

# Commit map evidence. Run separately for predicted, oracle, wrong, committing
# actual evidence after each process ends. Do not run this loop concurrently.
$PY -m ptdialect.asr_conditioning_controller prompt \
  --plan-file results/asr-conditioning/fine5-plan.v1.json \
  --map-evidence results/asr-conditioning/fine5-map.v1.json \
  --condition predicted --output results/asr-conditioning/fine5-predicted.v1.json \
  --allocated-model

$PY -m ptdialect.asr_conditioning_controller replay \
  --plan-file results/asr-conditioning/fine5-plan.v1.json \
  --map-evidence results/asr-conditioning/fine5-map.v1.json \
  --output results/asr-conditioning/fine5-routing.v1.json

# Commit all actual reports; freeze before a separate ASR test protocol.
$PY -m ptdialect.asr_conditioning_controller freeze \
  --plan-file results/asr-conditioning/fine5-plan.v1.json \
  --map-evidence results/asr-conditioning/fine5-map.v1.json \
  --predicted-prompt-job results/asr-conditioning/fine5-predicted.v1.json \
  --routing-evidence results/asr-conditioning/fine5-routing.v1.json \
  --output results/asr-conditioning/fine5-asr-policy.v1.json
```

Validation during implementation:10 model-free controls and CLI help passed. They exercise actual metric recomputation on synthetic strings, all-five completeness, CPU/partial rejection, actual MLX Metal proof, calibration identities, reference stripping, temperature/threshold application, allocation gates, oracle exclusion and global abstention fallback. No speech quality or conditional pipeline performance is claimed by these controls.
