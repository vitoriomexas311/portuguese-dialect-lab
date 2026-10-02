# Cross-cohort overlap and header audit

Protocol `cohort-overlap-audit-v1`, declared before this audit runs. This is read-only dataset QC and provenance analysis: it performs no classifier scoring, ASR, translation, speech recognition, biometric inference or speaker-identity investigation. It never changes a frozen cohort or audio file.

## Identities compared

- Exact supplied record IDs, which detect copied rows within the same namespace.
- Original `common_voice_pt_<number>` clip IDs, recovered only from records already recognized as Common Voice derived. These detect repeated source clips across release-specific prefixes or re-encoding.
- SHA-256 values computed from actual local audio bytes, compared against supplied per-record hashes and across cohorts. Byte equality establishes an exact recording duplicate, not a person's identity; re-encoded duplicates may have different byte hashes.
- Unchanged original Common Voice contributor `client_id` suffixes, normalized only for known source-prefix/dataset combinations: `commonvoice17`, `commonvoice22`, `commonvoice`, and the confirmed Common Voice-backed `covost2` prefix. The CoVoST acquisition owner confirmed its suffix is the unchanged 128-hex original contributor key, joined to historical Common Voice metadata. No arbitrary prefix or VoxForge account is normalized into that namespace.

Source account equality is useful for conservative grouping, but it does not establish a verified real-world identity. Different account keys cannot prove different humans. No attempt is made to link VoxForge accounts to Common Voice people.

## Cohorts and strict CoVoST exclusion

Compare frozen CV17 national/regional benchmarks, frozen CV22 broad-regional/hierarchical benchmarks, the mixed-source domain benchmark, reserved VoxForge challenge, and the associated raw CV17/CV22 national, fine, broad and hierarchy pools. The latter include the newly added CV22 Portuguese-European hierarchy accounts, even if some of their clips were later removed by QC.

Check the CoVoST translation challenge against the union of **all** those detection/evaluation and candidate cohorts. Require zero known source-account overlap, zero original clip-ID overlap, and zero exact audio-byte overlap. Report these independently. If a conflict exists, notify the coordinator and CoVoST owner so the challenge can be remade before testing; do not mutate detection benchmarks or silently remove a conflict in this auditor.

Cross-task reuse between national, regional and hierarchical experiments is expected. It means they are related benchmarks rather than independent replications. One clip can legitimately carry a national label in one task and a regional label in another. Multiple label strings across tasks are not automatically annotation errors. Conversely, the same exact clip assigned to different account groups, or one source clip ID resolving to different audio bytes, requires a documented provenance check.

## Header and integrity validation

Compute each distinct local audio path's checksum once. Use `soundfile.info` to inspect format, sample rate, channels, frame count and duration; do not run a speech or speaker model. Compare supplied duration with header duration using a declared tolerance of the larger of 0.1 seconds or 2% of supplied duration, accommodating modest MP3 container/decoder differences. Preserve missing-path, unreadable-header, nonpositive-duration and checksum discrepancies as failures or unresolved QC findings.

Audit within-cohort train/development/test intersections independently from cross-cohort reuse. Existing frozen records are never resplit. Verify all input manifest hashes are unchanged when the audit ends; a concurrently changed input requires rerunning against stable snapshots.

## Privacy and reproduction

Committed evidence contains aggregate counts only: no per-record filenames, account identifiers, audio hashes, manifest hashes, transcripts or translations. Detailed conflict identifiers and input snapshot hashes stay in a separately specified local artifact so owners can resolve genuine conflicts without publishing the source data.

```sh
python -m ptdialect.overlap_audit \
  --root /absolute/path/.artifacts/data \
  --evidence results/data/cohort-overlap.json \
  --private-details /absolute/path/.artifacts/data/cohort-overlap-details.local.json
```

Findings are appended after the code/protocol commit and actual audit. Zero-overlap or successful-header claims are reserved for observed results, never inferred merely from different filenames or dataset prefixes.

## Observed audit findings

All 12 present cohorts were inspected, including CoVoST and 11 detection/candidate cohorts. The audit verified **3,972 local audio paths**, representing **3,377 distinct actual audio-byte hashes**. Every header was readable; all files were mono. Observed sample rates were 16, 32 and 48 kHz. There were zero missing paths, supplied-hash mismatches, duration discrepancies beyond the declared tolerance or invalid headers. Every input manifest remained unchanged.

The **150-record CoVoST challenge has zero overlap** with the union of all other audited cohorts by original Common Voice account key, original clip ID, exact audio hash and exact record ID. This includes both the new CV22 Portuguese-European hierarchy raw pool and its frozen benchmark. All CoVoST account keys were recognized under the confirmed prefix convention. No challenge rebuild is indicated by this audit.

| Frozen cohort pair | Shared exact clips/audio hashes | Shared source account keys |
|---|---:|---:|
| CV17 national / CV17 regional | 137 | 14 |
| CV17 national / CV22 broad regional | 53 | 5 |
| CV17 national / CV22 hierarchy | 132 | 22 |
| CV17 national / mixed-source domain | 843 | 87 |
| CV22 broad regional / CV22 hierarchy | 443 | 47 |

The domain comparison deliberately retains the complete original CV benchmark. The hierarchy deliberately retains its Brazilian regional branch. These observations quantify paired reuse rather than additional independent evidence.

Cross-cohort partition cells also show two CV17 national-training clips in the separately partitioned regional test, and four national-training clips in the hierarchy test. Report the regional and hierarchical results as related task diagnostics; do not treat them as independent confirmations of an earlier model-selection result. Within **each individual frozen benchmark**, all train/development/test intersections are zero for account keys, exact audio hashes, original clip IDs and exact row IDs.

Across label schemes, 330 actual audio hashes occur with multiple label strings, as expected when national, regional and mixed-resolution targets reuse a recording. No exact audio hash is assigned to multiple normalized Common Voice account keys, and no original Common Voice clip ID resolves to multiple actual audio hashes in the audited cohorts. The aggregate cross-partition cells and all pairwise counts are recorded in `results/data/cohort-overlap.json`; detailed source identifiers and snapshot hashes remain local.
