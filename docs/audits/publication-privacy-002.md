# Public metadata privacy and source-license review 002

Reviewed committed snapshot `2ba9e73de5fdf9ed06a433340bc085f00ed309f7` on 2026-12-02 UTC. This includes the actual English DEV/TEST records, exported NATIONAL policy metadata and unlabeled functional-verification record. It excludes running/uncommitted external results, private files, historical Git versions, models, audio and reference manifests. No quality metric was recomputed, no raw candidate value was printed, and no final completion ledger was generated.

## Actual scan bounds and result

Inspected committed bytes for **692 JSON, 24 CSV, 210 Markdown and two text files** under `results/`, `configs/`, `docs/` and root README. The scanner inspected string-field structure and CSV headers without interpreting numeric quality fields. Checks covered raw 128-hex Common Voice account tokens, original Common Voice clip-name patterns, direct account/recording fields, speech/reference/output fields and string/token-ID sequences. No public JSONL, TSV or YAML appeared in this scoped snapshot.

**No confirmed raw-account, corpus-reference or prediction-text exposure was found in these checks.** No raw account-token/clip-name pattern, integer token-ID sequence or direct reference/transcript/account CSV column was detected. Scalar counts, token lengths, source/model hashes, aggregate identities and anonymous-group metrics remain metadata rather than transcript content.

The ten candidate JSON files were resolved as follows, without publishing their values:

| Files | Field | Disposition |
|---|---|---|
| `results/conditional-english/comparison.v1.json`, `comparison.v2.json`, `comparison.v3.json`, `selection.v3.json` | `custody.rule.selection.translation` | Identical selection-policy description, not a reference or translation hypothesis. |
| `results/data/covost-study-protocol.json` | `selection.translation` | Same policy description. |
| `results/pipelines/national.v1/evidence/sources/022-4e252c2aa2439242.json`, `026-de433da5fec6d2bb.json`, `029-1dd086d83a92a7e4.json` | First two: `custody.rule.selection.translation`; last: `selection.translation` | Byte-identical policy-description copies. |
| `results/data/common-voice-regional-audit.json` | `classes.*.original_descriptions[*].text` | Sixty-six intentional accent-label annotations supporting normalization provenance; not audio transcripts. |
| `results/data/falar-metadata-audit.json` | `group_fields.speaker_id` | Publisher grouping-field description, not an account value. |

Independently verified **all 32 exported `evidence/sources` JSON copies** against their original committed bytes and the export manifest's SHA-256 values. This establishes metadata-copy integrity, not independent experiments or fresh consent/permissions. The functional public record contains counts, bounded chunk intervals and evidence hashes, with no Portuguese/English strings; its private evidence bindings were not followed.

The sorted scanned-file path/SHA manifest has digest `c9a6e11bd58181b084de1154523896936aea2571b1fd13dc34da9bfcbbcb6c77` (canonical JSON, sorted keys, compact separators). The local ignored structural scanner's SHA-256 is `d29a01850e113826fb5d723eee492fc0ec175ac68b1e78ab40dd76092331b112`. Reproduction uses `git ls-files` for the stated scope and `git show SNAPSHOT:path`; candidate output contains only field paths, types and lengths, never values.

## Source/license disposition and limits

The [consolidated model index](../models/license-audit.md) retains separate exact artifact/runtime declarations: native converted Whisper MIT, OPUS and converted/base Qwen MT Apache-2.0, official Parakeet weights CC BY 4.0 and WavLM's card-linked CC BY-SA 3.0. The tokenizer repair changes runtime identity, not checkpoint or license. The [source audit](../data/SOURCE_AUDIT.md) and [domain cohort permission note](../data/DOMAIN_COHORT.md) preserve historical CC0, original VoxForge GPL and separate CORDIAL/CORAA NC/ND tracks; repository MIT does not relicense these sources or imply permission to redistribute trained artifacts. No new source-license contradiction or permission grant follows from this publication scan.

This is a bounded structural review, not guaranteed detection of arbitrary personal names or corpus text hidden under unexpected free-form fields. It does not erase the previously documented probe-publication history or inspect past Git versions. Later commits and any external results require their own publication review. The 65-second unlabeled functional verification establishes execution/coverage only, with no reference-backed dialect, ASR or English accuracy claim.
