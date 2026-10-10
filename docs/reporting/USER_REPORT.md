# Curated user report assembly

`ptdialect.user_report` prepares a navigable Markdown handoff without rescoring or choosing a model. The default report is `results/FINAL_REPORT.md` plus its source inventory. It consumes exactly three committed aggregate JSON sources: the dated research-record inventory, worldwide coverage table and DEV label-budget/data-growth table. `configs/user-report.json` supplies reading paths. Linked files are checked as tracked paths; their contents are not loaded. Raw experiment JSONs, manifests, models, audio, references and private ID indexes are outside this assembler.

The pending default includes no final detector, external-source, ASR or English quality result. File existence or an implementation/resource gate must not infer completion. Counts from `research-evidence-inventory.json` retain its source commit and are a snapshot, not a live census. Thirty primary plus eight supplemental configurations, 72 acquisition simulations, seeds, model checkpoints and repeated conditions remain distinct units. Historical failed/blocked/invalid/smoke records remain visible without being counted as completed quality experiments. Keep all 30 operational targets and the exact-target primary gate; broad parent/country support cannot promote leaves.

The coordinator can later include **already committed aggregate reports** through a separately committed manifest after actual final reporting is authorized:

```json
{
  "schema": "approved-final-report-sections-v1",
  "approval_context": "Coordinator authorized final aggregate assembly after frozen evaluations",
  "sections": {
    "detector": {
      "status": "completed",
      "summary": "Coordinator-written interpretation tied to the frozen validation choices; no test-based reselection.",
      "markdown_path": "results/final-detectors/README.md",
      "markdown_sha256": "ACTUAL_COMMITTED_MARKDOWN_SHA256",
      "evidence_json": "results/final-detectors/source-tables.json",
      "evidence_sha256": "ACTUAL_COMMITTED_JSON_SHA256",
      "evidence_schema": "frozen-final-detector-report-v1"
    }
  }
}
```

Other named slots are `external`, `asr`, `english`. Their valid statuses are `pending`, `partial`, `completed`, `blocked`, `failed`; partial/blocked/failed results still require actual pinned aggregate evidence. A missing section stays pending. Supply the actual downstream aggregate schema rather than guessing a future writer's format. Every nonpending JSON/Markdown pair must exist, be tracked and match its recorded SHA; JSON bytes must match committed HEAD. The coordinator-curated summary is retained as interpretation, not automatically certified as scientifically correct. The assembler validates source identity and schema, not completeness of a scientific campaign, source authorization or correctness of uninspected external reports.

```sh
PYTHONPATH=src .venv/bin/python -m ptdialect.user_report
# Only after coordinator authorization and committed actual aggregate reports:
PYTHONPATH=src .venv/bin/python -m ptdialect.user_report \
  --include-final-outcomes --outcomes configs/final-report-sections.json
```

Do not refresh legacy `ptdialect report` during a sealed evaluation merely to update this hub: that older writer scans experiment records. This assembler never triggers it. The canonical detector reporter remains the separate owner of exact freeze+recipe+benchmark grouping, fixed validation winners, duplicate-recipe/shared-population disclosures, saved intervals, missing cells and seed stability. ASR/English writers remain responsible for independent-reference provenance, fixed condition selection, failures and paired evidence. Linking them does not combine their scores, establish thirty-dialect coverage or add independent methods.

Before final delivery, inspect every newly generated graph in its originating report. The original coverage inventory and overseas gap plots were re-inspected during skeleton preparation: zero exact-target-primary leaves is explicit; unknown/unacquired support is `?`/null rather than zero; country/state/South parents are not leaf proof; published overseas interview/media/profile units do not become acquired speakers; rights/grouping availability gaps remain visible. Existing TRAIN-only augmentation changes no held-out split and establishes no newly primary-eligible fine label.
