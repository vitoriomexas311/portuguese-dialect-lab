# Aggregate downstream reporting without new model selection

`ptdialect.downstream_reporting` renders only completed, committed actual
measurements. Its preparation and controls use synthetic fixtures; no actual
report or private prediction is opened until the coordinator supplies the
outputs. A staged runtime, resource probe, training smoke, failed batch or
partial cohort is not a quality result.

## Supported inputs and plots

- **Generic Portuguese ASR:** committed `asr-conditioning-plan-v1` files bind
  all five native/MLX DEV candidates, their public report hashes, exact model
  and runtime metadata, and private prediction file hashes. Each separate
  cohort gets a speaker-then-label macro-WER bar chart and a per-label
  speaker-macro WER heatmap. The existing DEV global choice is retained and
  marked; the renderer never chooses a new winner. WER may exceed one.
- **Matched paired ASR:** `--paired` opens only the plan's hash-bound private
  prediction files. It checks unique IDs, exact order/digest/count, generic
  decoding and reference fields, then reuses `downstream_comparison.compare`
  with seed42 and default1000 speaker-stratified resamples. References, labels
  and contributor identities must align exactly. Only aggregate differences,
  intervals and cohort hashes are exported. The comparison uses the actual
  plan's global model and does not refit any model or select a route.
- **Controlled routing:** committed `controlled-asr-routing-v1` reports produce
  macro-WER and per-label panels for generic, predicted, oracle and wrong-label
  conditions. Oracle/wrong are explicitly reference-assisted controls and
  cannot become deployment candidates. This is independent-utterance quality
  replay, with no model-switch latency or English-conditioning claim.
- **Human-reference English:** committed `actual-english-dev-v1` DEV50 reports
  are grouped only with the same complete English cohort and upstream ASR
  runtime. Current sealed-test100 reports must bind the exact committed
  `sealed-english-selection-v1` object, selected recipe and comparator set.
  Panels show saved chrF++ and SacreBLEU (0–100), and only existing selected
  recipe1000-speaker intervals. Saved paired test intervals receive a separate
  panel. Missing intervals remain unmeasured; no English score or interval is
  newly computed by this renderer.

- **Actual selected-policy held-out ASR:** `actual-selected-asr-test-v1` must
  bind its committed `selected-asr-test-plan-v1`, unchanged source/cohort and
  DEV policy snapshot. Complete actual policy execution, selected/global clip
  and per-label support, and saved paired1000-speaker interval must agree.
  Separate panels show actual held-out WER, per-label WER and the saved paired
  difference. No DEV figure is relabeled as test.
- **Actual conditional English:** `actual-conditional-english-dev-v1` and
  `actual-conditional-english-test-v1` follow their own predeclared
  comparison/recipe/selection bindings. Actual complete conditional ASR must
  match the selected policy SHA and report `actual_conditional_decoding=true`.
  Generic English can never substitute. All three English mechanisms share
  the same frozen upstream conditional policy; test comparators remain the
  exact pre-test set. Existing saved English CIs/paired intervals are reused,
  without reading private English outputs or recalibrating/reselecting.

The producer's initial conditional-English test metadata omission was corrected
before actual outputs: the renderer requires an observed cohort exactly matching
frozen custody, complete human-English provenance/counts, source/scorer versions
and all private prediction file SHA bindings. There is no expected-only fallback.
Held-out ASR likewise requires selected/global private prediction SHA metadata.
These bindings are inspected as metadata without opening private outputs in the
saved-interval rendering mode.

The runtime's conditional execution flag describes the chosen policy, not
necessarily every utterance's realized route. Unknown/abstained decisions can
use generic fallback, potentially for every clip in a batch. Figures therefore
say actual conditional **policy** execution with fallback allowed; they do not
claim each utterance received a dialect prompt or an alternative model.

## Provenance and privacy

Public report bytes must match repository HEAD and their plan/selection SHA
bindings. Generic candidates must have identical benchmark identity, study
identity, evaluation-ID digest, clip count, 3–10s condition, label support and
declared recipe. Native/MLX model/runtime snapshots and completion proofs
must match. Partial, failed, smoke, mismatched or duplicated candidates fail
instead of yielding zero-valued bars. A fresh output directory is required,
preserving prior renders and measurements.

Public `sources.json`, aggregate `source-table.csv` and optional
`paired-table.csv` trace all figures to public paths/hashes and opaque cohort
and runtime identities. Private references/hypotheses, clip/account IDs and
per-clip edit arrays are not copied. English/routing inputs are whitelisted
rather than dumped wholesale. Source paths can identify private prediction
containers, but never their utterance contents. Hashes are pseudonyms, not a
claim that publicly enumerable identities are irreversibly anonymous.

The normal metadata-only mode never opens private predictions. Paired generic
ASR mode is a model-free metric recomputation over already generated outputs;
it does not read source audio, manifests, model artifacts or English-reference
files outside the bound prediction containers. Bootstrap intervals reuse
selection DEV speakers and do not correct adaptive selection uncertainty or
establish superiority. Separate tasks, labels and English studies remain
separate panels and source groups.

## Reproduction after an output handoff

Replace these placeholders with the actual committed files supplied by the
coordinator; do not infer missing filenames or create placeholder scores:

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m ptdialect.downstream_reporting \
  --asr-plans COMMITTED_NATIONAL_PLAN.json COMMITTED_REGIONAL_PLAN.json \
  --routing-reports COMMITTED_ROUTING_DIAGNOSTIC.json \
  --selected-asr-reports COMMITTED_HELDOUT_ASR.json \
  --english-reports COMMITTED_ENGLISH_DEV.json COMMITTED_ENGLISH_TEST.json \
  --conditional-english-reports COMMITTED_CONDITIONAL_DEV.json COMMITTED_CONDITIONAL_TEST.json \
  --paired --resamples 1000 --output results/downstream-report/VERSION
```

Only supplied sections render. Actual figure layout must be inspected after
the real handoff. Synthetic checks already cover completed-only acceptance,
hash/cohort/runtime mismatch, full-row retention, no private reads in metadata
mode, identical-prediction paired intervals, frozen English choice retention,
CI validation, WER above one, diagnostic labeling and absence of private
strings/IDs from exported JSON/CSV/Markdown/SVG. They do not measure speech or
translation quality.

The policy schema adapters live in `downstream_policy_reporting.py`. They
read public immutable metadata only and never invoke runtime policy gates,
which may verify source audio/model assets. Fixtures confirm actual conditional
decoding cannot be replaced by generic metadata, incomplete comparison sets
fail, source/cohort mismatches fail, and frozen choices survive even when a
synthetic comparator has a higher test score.
