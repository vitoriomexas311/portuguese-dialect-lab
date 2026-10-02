# Preregistered mixed-source training cohort

Protocol `domain-cohort-v1`, declared before any model run on this cohort. The goal is to compare actual source-aware methods D17, D18 and D20 against an appropriate same-pool baseline such as D12. Source labels identify genuine original VoxForge versus Common Voice recordings; no synthetic domain is invented.

## Fixed construction

- Preserve **every** existing record and train/development/test assignment in the frozen Common Voice 17 benchmark. Preserve its original JSON bytes as the prefix of the new domain manifest and verify the input file hash is unchanged. The original `benchmark.jsonl` is never overwritten or resplit.
- From locally cached, explicitly labeled VoxForge speech, require at least one clip of three seconds or longer per eligible account. Order accounts separately within each supplied variety by SHA-256 of `42:<account-key>`.
- Assign the first **12 pt-BR** accounts and **3 pt-PT** accounts to additional training. Within each account, order eligible clips by SHA-256 of `42:<record-ID>` and retain at most **10** clips. All additional training rows retain genuine source self-report labels and get `split=train`.
- Reserve every other eligible VoxForge account for a separate external challenge manifest, at most ten clips per account. Challenge rows have `split=test` and `cohort_role=external_challenge_only`. They never enter the combined domain training manifest or model fitting/selection.
- Exact-audio hashes matching any frozen Common Voice record are excluded from additional VoxForge training. Exact challenge audio matching any frozen Common Voice record or selected VoxForge training recording is excluded. Duplicate recordings within an account are removed before its clip cap. This uses audio equality, not challenge outcomes or inferred person identities.

Selected training-account counts must remain exactly 12 and 3. If any selected account has no usable nonduplicate clip, fail and require an explicitly revised protocol instead of silently substituting an account. Re-running preparation permits identical cohort files; a different existing output is never silently overwritten.

## Partitions and interpretation

The new local `benchmark-domain.jsonl` consists of the entire frozen CV17 benchmark followed by VoxForge **training only**. Its CV development/test records remain exactly the original records. A separate `challenge-domain-voxforge.jsonl` holds reserved VoxForge account groups. The acquisition worker reports aggregate challenge counts only, with no per-record challenge labels, transcripts or predictions in committed evidence.

VoxForge account keys are stable grouping proxies across its submission sessions. Different VoxForge and Common Voice account namespaces do not establish that they represent different real people. No identity linking, account deanonymization or real-world speaker investigation is performed. Exact-recording deduplication prevents that specific leakage mode; it cannot prove distinct biological identities across corpora or detect every re-encoded duplicate.

Both varieties must occur in both actual training sources. After the runner applies any class-balanced sample or per-speaker cap, it must check source-by-label coverage again before declaring D17/D18/D20 a valid two-domain run. Apply the comparator to the same actual sample and unchanged development/test records. Metadata source membership is training context for declared domain methods, never a hidden shortcut added to generic acoustic inference features.

The fixed CV test remains held out. The separate VoxForge challenge is reserved for evaluation only after method selection is frozen. Three pt-PT training accounts and two reserved pt-PT accounts remain a small population; even a favorable source-transfer result cannot establish broad robustness across all Portuguese varieties.

## Licenses and local artifacts

The cohort combines historical CC0 Common Voice with original GNU GPL VoxForge recordings. Keep the license on each local record, original license notices and source provenance. Do not claim that MIT licensing of repository code makes corpus-derived weights MIT licensed. Raw audio, transcripts, manifests, account IDs and trained weights remain local; this preparation step publishes none of them.

All inputs already exist locally. The module performs no network access or source download, no training, no ASR, and no challenge scoring.

```sh
python -m ptdialect.domain_data \
  --benchmark /absolute/path/.artifacts/data/benchmark.jsonl \
  --voxforge /absolute/path/.artifacts/data/voxforge_pt/manifest.raw.jsonl \
  --output /absolute/path/.artifacts/data/benchmark-domain.jsonl \
  --challenge /absolute/path/.artifacts/data/challenge-domain-voxforge.jsonl \
  --evidence results/data/domain-cohort-audit.json
```

The evidence commit follows preparation and records source hashes, preserved CV split counts, training source-by-label counts, challenge aggregates and overlap exclusions. It is acquisition/QC evidence, not a measured dialect or transcription result.
