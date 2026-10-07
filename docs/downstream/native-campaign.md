# Bounded native allocation and resumable evidence commits

`configs/native-campaign.v1.json` is a committed, static campaign over the already frozen native ASR queue. No audio/model/quality job has run while preparing it. New controller/watchdog modules leave every source hash in the native ASR and translation plans unchanged.

## First allocated stage: large-v3 infrastructure

The fixed training clip is selected lexically from the canonical national training partition, constrained to a whole 3–10 second file. It is 7.776 seconds, audio SHA256 `5a50922455f04b0c93759ffc0e8dac5c344efa620be28911b05711a1e59e5013`, with record-ID digest `3a09981f5d5bcc3cd28d4d68bfc8f7e2b239e92e79621aeb7baa5e6c5471098f`. No reference transcript, reference dialect or English text is sent to the native decoder. It is an infrastructure recording from training, not an evaluation/test example.

After the coordinator releases the exclusive model slot, run this single bounded stage from the integrated main repository:

```sh
PYTHONPATH=src .venv/bin/python -m ptdialect.native_campaign run configs/native-campaign.v1.json native-dev-001 --max-stages 1
```

This resolves the hash-pinned training record and invokes the equivalent exact native-wrapper recipe:

```sh
.venv/bin/python -m ptdialect.cpp_runtime transcribe HASH_PINNED_TRAIN_AUDIO --output UNIQUE_PRIVATE_ATTEMPT/native --model large-v3 --device metal --beam-size 5 --threads 4 --timeout-seconds 180
```

The campaign applies an additional **180-second outer deadline**, including Python/preprocessing/hash overhead, and aborts observed owned-tree RSS above 10 GiB (`10737418240` bytes). It requires the unquantized large-v3 model, native source/executable/library pins, beam 5 and actual successful Metal proof. It commits metadata-only model/device/memory/timing evidence, with `quality_metrics: not_run`. Raw native predictions/logs remain private. A failed probe remains failed and stops the controller; it never becomes medium, quantized weights or CPU.

## Remaining eight generic jobs

After a successful committed probe, the same command with `--max-stages 8` runs only remaining generic jobs, in this fixed order:

1. national-small
2. fine5-small
3. national-medium
4. fine5-medium
5. national-large-v3
6. fine5-large-v3
7. national-parakeet
8. fine5-parakeet

```sh
PYTHONPATH=src .venv/bin/python -m ptdialect.native_campaign run configs/native-campaign.v1.json native-dev-001 --max-stages 8
```

Each stage is synchronous and must exit, validate, checkpoint and commit before the next begins. Each generic native batch retains the existing 3600-second native deadline; the outer watchdog permits 3700 seconds for loading/preprocessing/scoring overhead and applies the same 10 GiB observed-tree RSS abort. The eight-job queue remains its own committed source/package/model/runtime/audio/cohort validator. The controller rechecks identities before each model, including a resumed long campaign. It does not resolve mutable models or auto-download another candidate.

The campaign's local exclusive controller lock prevents two controllers. The direct probe holds the same native-queue lock used by generic children; generic children obtain that lock themselves. These locks coordinate these tools, not arbitrary programs outside them. The coordinator still owns the actual machine-wide model allocation.

## Process-tree watchdog and scopes

The native wrappers deliberately create new process sessions. A watcher of only the outer Python process group would miss their RSS and could leave native children alive. The added watchdog follows observed PID/parent/group/start-time identities across nested sessions, tracks orphaned previously observed descendants, sums their RSS, and kills owned groups deepest-first. Start-time matching avoids treating an unrelated reused PID as an old owned child. Parent-first cleanup initially lost permission to signal an orphaned grandchild on this host; the corrected deepest-first order passed a real, model-free nested-session timeout control with no live owned survivor.

Resource observation samples every 0.2 seconds. Summed observed process-tree RSS is not isolated GPU memory or an OS hard memory cap and can miss transient peaks. Native `time -l` RSS retains its separate process scope. Unexpected external supervisor termination cannot be turned into a hard OS resource guarantee. Cleanup attempts verify no recorded owned live process remains; incomplete cleanup stops the campaign. No quality completion is inferred from a killed, timed-out, memory-limited or incompletely observed attempt.

## Immutable evidence, checkpoints and recovery

Each attempt creates a fresh private directory and immutable metadata event. Existing native/ASR output is not overwritten. `.artifacts/native-campaigns/ID/state.json` is only the atomically updated index into that append-only history. It records file digests and evidence commit SHAs. The private `attempt-start.json`, watchdog snapshots and logs retain interrupted diagnostics.

After every attempt, the controller commits only its owned metadata JSON under `results/asr/`, `results/asr-queue/` and `results/native-campaign/`. A recursive guard rejects raw prediction/reference/transcript payload keys. Explicit-path `git commit --only` preserves unrelated staged owner changes; a temporary-repository control verifies that behavior. No push, default-branch commit or history rewrite is performed. A codex/ branch is required before any model launch. If the evidence commit fails, a resume first retries that exact commit and starts no next model until it succeeds.

Completed attempts are skipped on resume. Failed attempts require `--retry-failed`, which makes a fresh numbered attempt and preserves the original failure. The controller stops after a failed stage; it does not silently skip it or fabricate a metric.

An externally interrupted running attempt requires metadata-only recovery first:

```sh
PYTHONPATH=src .venv/bin/python -m ptdialect.native_campaign recover configs/native-campaign.v1.json native-dev-001
PYTHONPATH=src .venv/bin/python -m ptdialect.native_campaign run configs/native-campaign.v1.json native-dev-001 --max-stages 1 --retry-failed
```

Recovery refuses while recorded descendants/controller remain live. It never decodes audio, overwrites old artifacts or infers a successful quality/resource result from an interrupted attempt. It commits the preserved interruption and partial scientific metadata, after which an explicitly allocated retry is possible. A missing watchdog snapshot is not proof of successful cleanup; the coordinator must still establish exclusive allocation before retrying. A changed source/package/model/manifest/plan requires a new versioned protocol, not editing the executed plan to pass its guards.

## Comparisons and later conditioning

`configs/native-asr-comparisons.v1.json` predeclares all six unordered model pairs within each cohort, 12 comparisons total, using matched IDs/references and speaker-cluster paired bootstrap intervals (seed 42, 1000 resamples). Primary ranking remains speaker-then-label macro normalized WER; corpus WER/CER are secondary. Intervals are pointwise and do not correct model-selection/multiple-comparison bias. Failed/unavailable candidates retain that status. The partially overlapping national and regional corpora are not pooled as independent observations; regional development has only 2–3 speakers per class.

`configs/native-conditioning-template.v1.json` is explicitly **nonexecutable** until generic results and frozen detector provenance exist. It declares generic/predicted/oracle/wrong controls and fixed prompt-map hashes, with selected model/pins and detector/prediction artifacts left unset. Select the generic Whisper candidate within each cohort before filling a new committed conditioning queue. A deployment-wide policy needs its own recorded selection, not an assumed universal winner.

The later predicted map must originate from the frozen chosen detector's label/reference-blind audio inference. No map is created by copying reference labels. Unsupported/abstained predictions use generic ASR; missing predictions are errors. Oracle and cyclic wrong labels are explicitly reference-assisted diagnostics. Generic baseline reuse must match the exact model/cohort/decode; prompt runs need fresh decoding with independent per-file state. No native dialect token or worldwide 30-dialect coverage is claimed.

Eight model-free controls cover nested-session ownership/PID reuse, actual lightweight timeout cleanup, completed-job skipping, commit-before-next-model, explicit failed retries, stale interruption recovery, refusal of live descendants and preservation of unrelated staged owner edits. There is no new ASR WER, translation score, large-v3 feasibility success or model throughput result in this preparation.
