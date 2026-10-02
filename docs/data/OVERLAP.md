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
