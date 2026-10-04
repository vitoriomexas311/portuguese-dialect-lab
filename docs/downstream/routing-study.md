# Does detected dialect help transcription?

The downstream study tests two concrete mechanisms: an explicit Portuguese
variety prompt for Whisper, and selection among independently measured generic
ASR models. Whisper's Portuguese language token does not identify thirty
Portuguese dialects. Conditioning is a hypothesis to test, not a capability
inferred from successful language identification.

Run generic candidate models on the identical development clip cohort first.
Each utterance is independently decoded, without context carried from another
speaker or file. `ptdialect.routing_study` then selects the lowest
speaker-then-label macro-WER global candidate, and the lowest speaker-macro-WER
candidate for each recorded label. Exact quality ties use the observed study
wall time, a development tie-break rather than a controlled latency claim.

Replay selects the real saved hypothesis produced by the routed model for each
utterance. It never edits its words. This avoids repeatedly decoding identical
audio just to change which existing result is selected. It is valid only for
the independent generic decoding used here; model loading, switching latency
and memory use must be measured separately for an actual deployed pipeline.

Four conditions are explicit:

| Condition | Source of routing label | Interpretation |
|---|---|---|
| Generic | No dialect label | Selected single global ASR baseline |
| Predicted | Detector prediction for every selected clip | Deployable candidate; unknown/abstained label uses the global model |
| Oracle | Existing corpus label | Reference-assisted diagnostic, never a deployable result |
| Wrong | Deterministically cycle to a different reference label | Reference-assisted sensitivity control |

Missing detector predictions are errors; there is no reference-label fallback.
Selection rejects sealed-test, failed, already-conditioned or mismatched-cohort
source studies. Public evidence contains route IDs, aggregate scores and
anonymous edit counts; all hypothesis text and the ID-to-prediction map stay
under ignored local artifacts.

```sh
.venv/bin/python -m ptdialect.routing_study \
  results/asr/COMPLETED_GENERIC_DEV_A.json \
  results/asr/COMPLETED_GENERIC_DEV_B.json \
  --predictions .artifacts/predictions/DETECTOR_DEV_MAP.json \
  --output results/routing/UNIQUE_DEV_STUDY.json
```

Paired 1,000-speaker-bootstrap intervals compare each condition with the same
global baseline. Routes are selected on the development speakers used for this
comparison, so these development intervals do not correct selection bias.
Freeze the route/prompt/model policy before a later held-out test. Report a
predicted-route result even if the oracle control improves more, and retain the
generic route if conditioning does not justify its use. A working prompt or
router alone is not evidence of more accurate Portuguese transcription.
