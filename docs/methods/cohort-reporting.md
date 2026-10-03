# Separate cohort reporting from saved evidence

`ptdialect.cohort_reporting.report_all()` produces `results/COHORTS.md` and a separate `results/cohorts/<key>/REPORT.md` for every saved validation comparison. It reads experiment JSON and the saved frontend cost table only. It never loads audio, feature caches, model artifacts, reference transcripts or manifests, and never trains a classifier. The existing main reporter remains independent.

```sh
python -m ptdialect.cohort_reporting --results results
```

Generate from integrated committed code after experiment records exist. Run metadata and the resulting source tables identify their originating commits; reporting does not retroactively make an unrun method measured.

## Exact grouping and counting

Validation means `evaluation_split="dev"`. A cohort requires exact ordered labels, evaluation digest, training digest, duration cap, labeled fraction, seed and benchmark track. Equal class counts are insufficient: two national labels, five regional labels, another corpus version or a different set of evaluation/training IDs must stay separate. The ordered label list also preserves the meaning of probability/confusion columns. Conflicting nonempty portable benchmark identities split an otherwise identical cohort further; unknown identities are not silently assigned to one conflicting dataset.

Records missing complete cohort identity are listed in the index as incomplete/unassigned. A failed, blocked, timed-out or running record has no plotted score even if it contains a stale metric field. A missing/invalid completed metric is also unmeasured. Zero F1 is displayed only when a completed valid saved score actually equals zero.

Within one cohort and method ID, the highest saved validation macro-F1 supplies that method's plotted point. All configurations and attempts remain linked. Recorded C overrides are marked, and D32–D34 retain their adaptive-follow-up label. Two C values are two configurations of one method, not two independent methods. Selecting the best observed validation variant introduces adaptive selection optimism; it does not produce an independent accuracy estimate or replace the frozen accuracy/speed selection policy.

There is no overall winner across cohorts. Each report states its exact labels, track, label-level metadata, training/evaluation contributor-account support and available per-label account counts. Counts derive only from saved metric/prediction metadata; unavailable counts stay unrecorded. Anonymous accounts are not independently verified real-person identities. National-variety results do not validate fine dialects, while regional self-reports require caution about overlapping labels and small groups. Domain/hierarchical claims require their own explicit labels and provenance rather than inference from a model name.

## One figure pair per cohort

Each cohort gets one combined PNG/SVG figure with four panels, keeping the four required views together instead of generating many tiny figures:

- A bar chart of one selected validation configuration per method, with overrides marked.
- A method-by-label recall heatmap; unavailable cells are blank, not zero.
- Saved accuracy/coverage curves for up to three high-scoring methods, with explicit confidence status.
- Quality versus compatible estimated frontend-plus-head compute rate, omitting unknown costs.

Coverage curves default to **uncalibrated** unless a saved status explicitly identifies scaling/calibration. Temperature scaling is not a guarantee under new sources or unseen varieties. These curves describe accepted-example accuracy and must not be confused with overall accuracy that penalizes abstention.

The cost panel uses `costs.feature_cost`, verifies recorded frontend identities against timing provenance, and adds actual `predict_seconds / evaluation_audio_seconds`. Different duration conditions, missing/incompatible identities or missing actual timing leave cost unknown. ASR/phone frontend stages without measurements remain unknown. No cache-hit wall time becomes deployment latency. The displayed rate still excludes file decoding, loading and other unmeasured stages; consult [latency limits](latency.md).

## Source data and final tests

Every cohort includes `source-table.json` and `source-table.csv`: all saved run paths/digests, statuses, measured scores, selected-point flags, parameters, confidence status, relevant metrics, code commits and cost provenance. Figures derive from these same selected records. Paths are relative to the results root; the Markdown links resolve directly to original JSON. The generator also records the cost-table digest.

Saved `evaluation_split="test"` records appear only in a separate index section with their freeze-metadata status. They never choose a validation configuration, enter validation panels or alter a cohort's selected points. This module does not aggregate test seeds/durations or assert a formal held-out result before the campaign's final handoff.

Six lightweight reporting controls passed before real report generation. They verify separation when labels/IDs/seed/duration/fraction/track differ; additional separation for conflicting dataset identities; failed metrics remaining unmeasured; C variants sharing one method count; test results excluded from selection; cost identity/unknown handling; and fixture-only PNG/SVG creation with traceable source tables. The fixture scores test rendering/control logic, not Portuguese performance.
