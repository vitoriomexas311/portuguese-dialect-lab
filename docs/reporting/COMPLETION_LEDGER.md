# Homogeneous completion/status ledger

This additive ledger complements `scripts/research_inventory.py`; it does not change its legacy consumers or the detector/backend implementation. Preparation is source/fixtures only. Do not generate the real ledger until the coordinator says all intended runs have finished and their actual evidence is committed. The CLI refuses all Git/result access unless `--final-records-authorized` is supplied. That flag records workflow intent, not independent permission or a technical guarantee of scientific completeness.

## Evidence units

`configs/completion-ledger-profiles.v1.json` maps recognized exact schema/kind values to category, role and quality semantics. Existing schema-less producers require exact content signatures, plus their homogeneous namespace when available: detector experiments; retrospective AL simulations; native attempts and queue envelopes; actual native/Qwen ASR study records; generic sealed English tests; implementation-test/reproduction records; functional inference. An unknown explicit schema never falls through to a familiar legacy signature. Missing, malformed and unknown records remain unclassified with path/hash and explicit missing status, rather than silently disappearing or becoming completed/failed.

Keep separate categories for detector experiments, active-learning simulations, native/Qwen campaign wrappers, actual ASR studies, conditioning prompt wrappers, routing replays, policy freezes, actual held-out ASR, generic/conditional English DEV/test100, external freeze/evaluation, functional preparation/inference, implementation tests/reproduction, and plans/bindings/report QA. Every top-level record has its committed path, SHA, declared schema or explicit legacy profile, role, exact reported status, actual code commit when supplied and a separate reported source/prepared commit. Missing code metadata remains null; current HEAD is not invented as a past run's code commit.

Counts are grouped by **namespace+category+producer profile**, preserving exact raw status strings (including blocked_data, timed_out, invalid_provenance, failed, not_run, smoke_passed, running and producer-specific statuses). No undifferentiated grand total is emitted. A completed wrapper is not an additional quality run; a frozen or prepared object without status remains not_reported with its recorded frozen/model-run metadata. The ledger inventories existing records, not stages that never produced a committed record; absence cannot establish zero attempted or completed work.

Measured-quality fields are **producer-reported claims**, not independently verified quality. Recognize actual scored fields/flags where each writer defines them, retain explicit unscored smoke/preparation and do not infer success from filenames. English TEST records report selected/comparator recipe count separately from the single cohort-evaluation record. A partial/failed record cannot claim completed recipe quality even if some nested results exist. Test suites and functional behavior are implementation evidence, not speech accuracy.

### Offline/tokenizer repair evidence

These exact additional schemas are explicitly registered, so actual interface diagnostics are not mistaken for English-quality studies or left with silently inferred semantics:

| Producer schema | Category / role | Evidence unit |
|---|---|---|
| `current-core-verification-v1` | Core tests / implementation control | One producer verification record; reported test counts remain implementation evidence. |
| `offline-opus-cache-preflight-v1` | Runtime preflight | Cache/tokenizer/identity check; no translation quality. |
| `english-offline-loader-transition-v1` | Prospective runtime transition | Source/parity/provenance declaration; not another model execution. |
| `mlx-mt-tokenizer-container-diagnosis-v1` | Runtime diagnostic | Interface diagnosis; `reproduced` is retained as the exact status. |
| `mlx-mt-tokenizer-flat-list-preflight-v1` | Runtime preflight | Token/container compatibility check; not English quality. |
| `mlx-mt-functional-generation-smoke-v1` | Synthetic functional smoke | One bounded execution record, not a corpus-reference evaluation. Two requested/completed synthetic strings are scalar workload counts, not two methods or quality runs. |
| `english-mlx-tokenizer-transition-v1` | Prospective runtime transition | Exact recipe/parity/source transition; no new family or accuracy claim. |

All seven profiles are ineligible for scientific execution counts and explicitly have nonquality semantics, even when their raw status says `completed` or `passed`. Original failure reports remain in their existing actual-English schema/status category; the later repair does not erase or convert them. A future unregistered version remains explicitly unclassified. The copy-precedence rule below also applies to these schemas. Only safe top-level synthetic workload/access flags are exported; nested generated strings, references and private paths remain excluded. This profile extension runs fixtures only and does not authorize the final actual census.

## Dependence and duplication

Exported `results/**/evidence/sources/**` objects are **copied public metadata**, with precedence over the payload's execution schema. The ledger preserves their declared schema, recognized payload profile, status and code/source commit, while changing their category/role to `copied_public_metadata`/`metadata_copy`. They have no additional scored-recipe claim and are ineligible for scientific execution counts. An unknown copied schema remains explicitly unclassified at payload level; a copy location does not certify its scientific meaning. Exact byte-duplicate disclosure still links a copy to its original when both are committed. Similar-looking names outside the exact directory components do not trigger this rule.

The verified composite policy is configuration/freeze metadata. `verified-derived-asr-dev-evidence-v1` and `verified-derived-english-dev-evidence-v1` are derivations of already measured DEV evidence, preserving their reported status without becoming new quality measurements or executions. A copy of a derivation remains a copy. These roles distinguish publication packaging from model runs; missing statuses remain `not_reported`.

Retain benchmark/study/evaluation/training digests, duration, seed, label budget, method/model/condition and safe cohort counts where supplied. Disclose exact byte duplicates, repeated detector recipe signatures and matching cohort signatures; no score/ranking/model selection is computed. Missing comparable digests mean dependence unknown, never independent. Fields describing hyperparameters or feature routing enter recipe digests but private IDs and text do not enter exported metadata. Public wrapper links identify underlying study records without opening them recursively. The real ledger can therefore show multiple evidence records for the same process/study without inflating independent methods or people.

Functional fixture schemas indicate preparation only: continuous audio acquisition, finite-sample QC, expected 65-second chunking and actual_inference_chunks=not_run do not complete functional model inference. Preserve staging history entries as separate **embedded history units**, never extra top-level runs. Syntax error, size guard rejection, decoder-warning staging and sequential staging remain exact recorded statuses. Core reproduction records retain passed/failed suites and test counts; an earlier empty-environment install/import attempt stays a nested setup failure rather than a classifier failure or code regression. Unstructured narrative error counts are not fabricated into numeric test fields.

`functional-national-pipeline-verification-v1` is separately registered as **actual functional-execution verification**, rather than fixture preparation. The producer's `verified_functional_only` or `failed_functional_verification` status remains exact. Safe reported duration, native-call count, Metal proof, empty-chunk counts, reference-accuracy availability and timestamp-validation flags are preserved. One successful 65-second/three-call verification remains one functional record; neither three calls nor nonempty strings become three accuracy studies. This unlabeled execution is ineligible for reference-backed scientific quality/method counts. Private chunk text, evidence paths and nested outputs are excluded; the ledger records producer metadata without rerunning or adjudicating the functional result.

### Cached external-primary comparison

`external-primary-contrast-plan-v1` is planning metadata. `external-primary-contrast-result-v1` is one **cached external comparison execution**, with `execution_mode: cached_frozen_heads_only`. Its three nested frozen D38/D34/D11 recipes are a workload/comparator count, not three additional foundation methods, fresh frontend executions or independent replications. Safe cohort and no-refit/no-audio/no-frontend flags remain visible. The original matched .8 training-budget artifacts and the main full-label chosen-deployment external result have different training budgets and stay in separate categories; their metrics are not pooled.

The ledger records a completed cached-comparison metric claim only with the producer's full 830-clip/92-account scope, all three structured closed/deployed metric objects, `quality_scored: true`, unchanged policy/calibration/source-audio/frontend/selection flags and clean completed guard. Explicit smoke/unscored, incomplete recipes, changed execution flags, malformed/failed guards and failed attempts never receive a completed cached-quality claim. The claim is producer-reported metadata, not independent rescoring or reference validation. One valid result exposes three nested scored-recipe claims; copies expose none. Detector configuration counts still come only from their original detector-run schema. No extra method is invented from a cached comparison.

## Access and reproduction

The actual assembler reads **committed bytes via git show HEAD** for public `results/**/*.json`; worktree updates and untracked outputs are excluded. It does not follow private paths, manifests, artifacts, logs, references or model links and never opens audio, raw source text or weights. Its own output directory and the legacy derived inventory are excluded to prevent self-counting. Unknown source audits/summary schemas may appear as unclassified public records; they do not become experiment failures. Only whitelisted scalar metadata, source hashes, counts and aggregate identity digests are exported, never nested predictions/reference text/raw speaker IDs.

```sh
# Source/fixture preparation: no actual result generation.
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p test_completion_ledger.py -v
# Later, only after coordinator signals final committed records are ready:
PYTHONPATH=src .venv/bin/python scripts/completion_ledger.py --final-records-authorized
```

Outputs: `results/completion-ledger/{README.md,records.csv,source-tables.json}`. Inspect unclassified profiles before giving their scientific meaning; extend the source mapping with a documented actual producer signature rather than guessing from a path. The Markdown and CSV expose per-unit completion/failure statuses and source identity. They do not certify models, references, licenses, external-machine reproducibility or completion of the entire proposed 30-dialect goal.
