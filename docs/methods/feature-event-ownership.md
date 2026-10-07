# Per-run ownership of feature events

Feature vectors and scores can be genuine while a result's provenance is
incorrect. The original runner read every global `events.jsonl` line appended
after a byte offset. A concurrent cache-only job could append valid events
inside that interval; the runner would then attribute those unrelated events
to its own model. Filtering by elapsed time or feature name is insufficient:
two jobs can use different Whisper checkpoints, or the same checkpoint on
different cohorts, at overlapping times.

`feature_event_capture.capture_feature_events(cache_dir, owner)` now redirects
append opens to the **exact resolved global event path**, in the current
Python process only. Each scope writes a new UUID-named file under
`.artifacts/features/.events/`. The frozen feature writers still execute their
original code, including recursive fusion calls. Model weights, vector
caches, keys, implementation hashes and lock operations remain unchanged.
Other processes keep their original file handles and event destinations.

Only this scope's file supplies the runner's `feature_events` and
`feature_identities`. Public result JSON embeds those events and records the
private log's path, owner, SHA-256, event count and capture-helper source hash.
It also retains the original global-source path for audit. The private log
is never appended back into the shared log. Cost analyses must inspect the
embedded public events as well as historical evidence and deduplicate them;
the global log alone is no longer a complete catalog of new computations.

The scope restores `Path.open` on ordinary errors and refuses nested or
concurrent capture scopes within one process. Unrelated paths, cache reads,
model locks and global event reads retain their usual behavior. Destructive
or non-append writes to that exact global event file fail during capture.
The caller snapshots partial owned progress in a `finally` block, so an
extraction failure can retain genuine events without claiming completion.
This is a process-local attribution mechanism, not a security sandbox or a
claim that arbitrary threaded feature jobs may run concurrently.

Runner training/evaluation extraction uses one scope; development calibration
during an authorized frozen-test recipe uses a separate scope and separately
named `calibration_feature_events`/`calibration_feature_event_log` fields.
The D27 active-learning extension uses the same capture inside its cache-only
preflight and consumes only its owned events. The legacy AL branch remains
unchanged for exact historical behavior. Historical records are not silently
rewritten by this patch; any provenance invalidation/replay requires explicit
preservation and audit by the coordinator.

Synthetic controls cover an injected foreign global event, unchanged unrelated
opens, exception/nesting restoration, destructive-write refusal, actual
frozen scalar and recursive fusion writers using prebuilt synthetic cache
entries, and runner serialization. These controls do not load a speech model,
read audio, or access a real sealed-test cohort.
