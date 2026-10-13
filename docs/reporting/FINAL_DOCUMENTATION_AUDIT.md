# Final documentation and publication audit

Reviewed source snapshot `68f54eb32e6f7d3eb0df1800672c4603966ffda9` on 2026-12-01. This is a documentation/source-metadata audit, not a new quality evaluation. No private references, models, audio, pending downstream outputs or new detector predictions were opened. The final completion ledger was not generated.

## Coverage and permission findings

The taxonomy and committed coverage source table have identical thirty target IDs and statuses: **zero exact-target primary-supported, four exploratory and twenty-six unsupported**. The inventory contains twelve Brazilian, ten Portuguese and eight overseas targets. All primary-supported flags are false. Broad national, state/macroregion and mixed-resolution benchmarks do not establish those leaf targets. CV17/CV22 accounts and recordings overlap; their counts cannot be added as independent people or replications. Added training-only material does not fix the held-out regional account limitations.

[The overseas audit](../data/OVERSEAS_COVERAGE.md) correctly distinguishes unknown/unacquired speech support from measured zero, corpus rights from article licenses, habitual Portuguese communities from generic learners, and Portuguese from Portuguese-based creoles. PALMA/Praia remain promising access/grouping leads rather than completed coverage. The restricted CORDIAL pilot creates no validated new dialect dataset.

Two definite acquisition-status errors in [SOURCE_AUDIT.md](../data/SOURCE_AUDIT.md) were corrected: audited historical Common Voice acquisition did occur, and four original CORDIAL excerpts were acquired for the private NC/ND alignment pilot. The [central model-license index](../models/license-audit.md) now links the exact later staged native/Qwen/MT/alignment distributions and their existing audits. No new permissions or blanket MIT rights are inferred.

## Remaining final assembly updates

1. Keep the root README's downstream pending status until the coordinator authorizes completed aggregate outcomes. Then update README and [FINAL_REPORT.md](../../results/FINAL_REPORT.md) together from the approved final-outcomes manifest. The existing default assembler command explicitly regenerates a pending skeleton; the final handoff should give its actual approved `--include-final-outcomes --outcomes PATH` reproducer.
2. Replace the dated 193-record inventory snapshot with the final schema-aware ledger only after all intended scientific records are committed. Keep configuration counts, repeated seeds/budgets, seventy-two retrospective acquisition simulations, actual quality studies, process attempts and preparation/test records separate. Do not infer success from filenames or missing statuses.
3. Add final navigation to actual ASR development figures and the [regional reference diagnosis](../../results/data/regional-reference-audit/DIAGNOSIS.md). Its sparse-account aggregation issue is not evidence that an accent is inherently difficult or that a reference is wrong. Preserve the complete unchanged benchmark.
4. Label old staging/preparation prose as historical or link its subsequent result: [REGIONAL_EXPANSION.md](../data/REGIONAL_EXPANSION.md) still says no CORDIAL audio was acquired; [the Qwen candidate](../methods/qwen-mlx-candidate.md), [ECAPA feasibility](../methods/ecapa-feasibility.md) and [medium staging](../methods/whisper-medium-staging.md) describe gates later run. [Native Parakeet](../downstream/parakeet-native.md) retains an early Qwen-fallback paragraph. [Qwen MT staging](../downstream/qwen3-mlx-mt.md) describes its preparation phase, which must not be mistaken for the eventual run status. Preserve historical observations rather than rewriting them as if later evidence existed originally.
5. Before the final ledger, classify exported composite policies as configuration/freezes, derived DEV wrappers as derivations, and `results/**/evidence/sources/**` as copied metadata. Copies must not inflate execution counts even if their payload has a recognized execution schema. Additional figure/source-QA schemas can remain explicitly unclassified until registered; that is not a failed or zero-completion experiment.

## Public aggregate privacy inspection

Inspected all **607 committed JSON files under `results/` and `configs/`** at the source snapshot using string-field structure; numeric quality values were not interpreted. A separate scan covered twenty-two CSV, seventy-five Markdown and two text files in those directories. No private path was followed, and no candidate value was printed or added to this report.

No 128-hex Common Voice raw account token was found. No CSV contained direct account-ID or corpus-reference/transcript columns. Four JSON files triggered structural candidates; all were resolved as metadata rather than corpus speech or raw account IDs:

| Exact file | Candidate field(s) | Disposition |
|---|---|---|
| `results/conditional-english/comparison.v1.json` | `custody.rule.selection.translation` | Selection-policy description, identical to the protocol statement below; not an English reference/output. |
| `results/data/covost-study-protocol.json` | `selection.translation` | Selection-policy description; not a corpus translation. |
| `results/data/common-voice-regional-audit.json` | `classes.*.original_descriptions[*].text` | Sixty-six intentional accent-label annotations supporting normalization provenance; not audio transcripts. |
| `results/data/falar-metadata-audit.json` | `group_fields.speaker_id` | Description of the publisher's grouping field; not a supplied account value. |

This bounded structural inspection found no confirmed exposure in its checked fields. It is not a guarantee against arbitrary names, transcript text embedded under unexpected free-form keys, later uncommitted files, or identifiers represented differently. Preserve the existing rule that source speech, full references, account keys and private prediction text remain outside Git. Published anonymous account ordinals are grouping proxies, not identities.
