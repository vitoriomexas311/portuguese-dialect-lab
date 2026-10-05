# CoVoST internal study protocol v1

This protocol is committed before any CoVoST downstream model-quality inspection. The original 150-record official-test challenge remains byte-for-byte unchanged with SHA-256 `212b52125b5e42f7019d21bbe21bbcd78ed888c82309a8e3f39f022a8bb27cdc`.

Create a separate `manifest.translation-study.jsonl` containing **50 study-development and 100 sealed-test contributors**. All 150 records have distinct supplied contributor IDs. Sort those IDs, shuffle with Python `random.Random(42)`, assign the first fifty groups to development and the remaining hundred to test. Preserve record order, every reference, and `original_official_split: test`. This is an internal study partition, not a claim that CoVoST officially provides this dev/test assignment.

```sh
python -m ptdialect.translation_data \
  --prepare-study .artifacts/data/covost2/manifest.translation-test.jsonl \
  --output .artifacts/data/covost2
```

ASR model and dialect-conditioning policy selection primarily use CV17/regional development Portuguese transcription references and WER. Use the fifty-contributor CoVoST study dev partition to compare text-translation/cascade versus direct speech-translation candidates. Select highest development chrF++, then SacreBLEU, then lower measured runtime only for exact metric ties. Report the best observed development score, without claiming universal or statistically established superiority.

Before accessing sealed-test quality results, record the selected pipeline, exact model/runtime revisions, preprocessing, decoding and any validated conditioning/prompt policy. Evaluate frozen chosen pipelines on the hundred sealed-test contributors afterward. Do not choose a new winner or tune thresholds/prompts from their scores. Any predeclared comparator must be named in that frozen selection record.

The original source data's test split is preserved as provenance. Original 150-all-test output is not a selection set. Account/clip/audio isolation audits remain applicable because partitioning changes only study metadata. Reference texts and audio remain local. The seal is a procedural policy; local files are technically readable, and this document does not claim technical access enforcement.

`results/data/covost-study-protocol.json` records source/study hashes, group-assignment digests, sizes and acquisition code identity. No actual translation quality or model run is implied by creating this partition.

## Executable sealed-study recipe

`asr_study` also validates the frozen native model/runtime pins and actual binary/library hashes before decoding a test clip. The selection JSON must contain `test_recipe` with `beam_size`, `maximum_per_label`, `minimum_clip_seconds: 3` and `maximum_clip_seconds: 10`; `native_candidates` keyed by `BACKEND:MODEL` using the strict native-adapter schema; and `native_builds` keyed by backend, with exact binary and library hashes. Whisper uses the declared beam size. Parakeet has no beam-size API and its result records `beam_size: null`.

For this study's hundred test contributors, set `maximum_per_label: 10000` and invoke `--limit-per-label 10000`; the development default of fifty must not accidentally cap the sealed test to fifty clips. Preserve actual selected counts and the evaluation-ID digest in every result.

A text-translation cascade additionally requires `translation_revisions` mapping its exact model ID to a full immutable commit. Non-generic prompting requires a `conditioning_prompt_digest` matching the declared map. Requested model/task/backend/condition/translator combinations must already occur in `allowed_native_runs`. None of these guards selects a winner using test quality; the development choice is committed first.
