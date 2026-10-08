# Shared-log incident and exact cached replay

The original 26-minute medium-encoder fine-development run actually extracted
558 vectors and fitted its classifier, but its provenance reader also collected
three unrelated D36 cache-hit events from the shared log. That produced four
reported feature identities for a single-encoder experiment. Its original
completed JSON is preserved byte-for-byte here. The experiment record is marked
`invalid_provenance` and cannot select a finalist. Its original private model
artifact was retained unchanged.

The fix redirects event appends to a unique per-process log while leaving the
frozen extractor, model lock, waveform processing and content-addressed vector
cache unchanged. New experiments derive identities only from their owned log.
Public embedded events provide reproducible timing provenance without merging
them into the shared legacy log. Separate controls cover failure restoration,
foreign-log injection, recursive component writers and calibration capture.

The [guarded replay](replay.json) used all558 existing medium vectors: zero
encoder, waveform or MLX worker calls; exactly one medium identity; all142
evaluation IDs, labels and contributor groups unchanged. Every probability
reproduced exactly (**maximum difference0.0**, zero changed argmaxes). The
speaker-balanced development macro-F1 remains **0.255576**, below the existing
three-encoder ensemble. The entire replay guard took2.90seconds. No score or
weight was edited to obtain that agreement.

The initial [incident audit](audit.json), [unaltered observed completed record](original-completed-result.json),
[replay guard](replay-guard.json) and new experiment link in `replay.json` retain
the distinction between original extraction cost, invalid metadata, the source
fix and the valid repeat measurement. These are development results and
implementation evidence, not final-test performance.
