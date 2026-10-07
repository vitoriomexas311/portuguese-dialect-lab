# CV22 can add fourteen task-new regional training accounts

The B audit admits **14 new-to-local-pool accounts, 26 clips and 143.480 seconds of first-ten-second audio** (150.084 original seconds). It preserves all original657 CV17 records and excludes every locally acquired CV17 account, locally retained original recording and supplied global holdout key, including all150 reserved CoVoST accounts. This reaches the coordinator's ten-account feasibility trigger, but adds only **2.39 minutes** of cropped speech. Many new accounts have one clip. No augmented benchmark or quality score was created by this audit.

| Canonical self-report category | Original train groups / clips | New B groups / clips | Proposed all-label train groups / clips | Original dev / test groups |
|---|---:|---:|---:|---:|
| Interior São Paulo | 6 / 79 | 3 / 4 | 9 / 83 | 2 / 2 |
| Mineiro | 7 / 74 | 4 / 6 | 11 / 80 | 3 / 3 |
| Nordestino | 9 / 105 | 3 / 11 | 12 / 116 | 3 / 3 |
| Carioca | 10 / 112 | 3 / 3 | 13 / 115 | 3 / 3 |
| Paulistano | 4 / 46 | 1 / 2 | 5 / 48 | 2 / 2 |
| **Total** | **36 / 416** | **14 / 26** | **50 / 442** | **13 / 13** |

The original development142 and test99 clips remain unchanged. New clips increase training clip count6.25%, and training account count38.9%; these are different annotation-effort proxies. All class totals and dev/test counts still fail primary eligibility. Extra training speech cannot repair two/three-account held-out uncertainty, create overseas Portuguese coverage, or upgrade self-report into independently judged dialect truth.

## Exclusion sensitivities and scope

| Policy | Existing account exclusion | Accepted groups / clips | First10s audio |
|---|---|---:|---:|
| A sensitivity | Original fine62 accounts, plus common original-audio/global-holdout safeguards | 14 / 26 | 143.480s |
| **B main** | All135 accounts in locally acquired CV17 national/regional pools, plus every global holdout | **14 / 26** | **143.480s** |
| C stricter sensitivity | B plus all3,025 accounts in full CV17 validated metadata | 13 / 25 | 140.456s |

C excludes one Carioca account with one3.024-second new recording because that account appears in unselected historical metadata. That does not establish a reason to reject it as task-new under B. No B clip key appears in the full original validated metadata, and no accepted account appears in existing frozen CV22 training or protected holdouts. They are not asserted to be globally new people or newly registered since release17.

The audit normalizes only unchanged known Common Voice publisher client-ID suffixes. All source-supplied speaker/session keys, exact clip keys and actual file SHA-256 values in frozen dev/test sets are protected, including all150 original CoVoST reserved contributors. This covers248 unique recognized Common Voice holdout accounts and1,859 unique protected audio hashes; unrelated VoxForge keys remain literal and are never linked to Common Voice people. Candidate accounts with mixed canonical fine labels, explicit incompatible national variants, contradictory clip/audio labels, invalid exact-map provenance, missing/changed audio or cross-account candidate audio ownership are rejected. None of those additional conflict categories affected the admitted14 accounts.

All1,526 locally retained CV17 audio files were referenced by the audited raw/frozen pool manifests; there were zero unreferenced files. Their actual bytes were hashed, and original/protected declared audio hashes agreed. This is **not** a hash audit of every unextracted recording in all validated release17 archives. Full publisher metadata supplies historical account/clip sensitivity, without any speech decoding. The maximum20 distinct clips per new account did not increase counts beyond existing bounded acquisition; supplied durations, rather than new listening/recognition, establish the three-second condition. Intelligibility/content quality was not newly verified.

The five exact mappings remain unchanged in [the pinned configuration](../../configs/taxonomy.cv22-mappings.json). São Paulo state and Southern Brazil parent/broad categories were not promoted to fine leaves. Source release22 mirror remains `fsicoli/common_voice_22_0@ae911de250fe9375d08e2daa2105b671d659d446`, with the existing [historical CC0 basis](COMMON_VOICE_HISTORICAL_BASIS.md) and [source conversion/rights limitations](REGIONAL_EXPANSION.md). No new download, raw redistribution, endorsement, legal-review or model-weight change occurred.

## Bounded next proposal

Prepare a separately versioned training-only dataset with the **exact original657-record byte prefix** followed by these26 original-labeled CV22 records marked TRAIN. Do not overwrite the original file. Compare only the frozen shortlist recipes after medium/D38 screening, with **full labels1.0 for both original416 and augmented442 training rows**, identical full original142 development IDs, and unchanged C/checkpoint/pins. This avoids reshuffling which original accounts are labeled when extra accounts change an .8 random mask. Preserve the original .8 campaign and the separate original full-label comparisons.

Any beneficial augmented deployment choice needs its own benchmark identity and separate selection freeze before global test seal. Passing an augmented manifest into the original committed selection is invalid. Do not select another C/model from these unknown outcomes, resplit original records or report the unchanged old test accounts as a new independent evaluation. This is a bounded data-growth feasibility study, not a promise of accuracy improvement.

Evidence: [aggregate audit](../../results/data/cv22-fine-training-growth.json), [protocol](CV22_TRAIN_GROWTH_PROTOCOL.md), [audit source](../../src/ptdialect/training_growth_audit.py), [related-release overlap](OVERLAP.md). Original manifest SHA-256 remained `61b661a57b4c936e0a162859b0f3c29cf9114cf45ea27442e39b12aa8afd00d8` before and after. Exact admitted/rejected account/clip/hash details remain private, with the private audit's SHA-256 in the aggregate evidence.
