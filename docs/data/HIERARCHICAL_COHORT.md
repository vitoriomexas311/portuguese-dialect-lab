# Mixed-resolution Common Voice 22 hierarchy

A separately prepared cohort supports a real hierarchical modeling experiment without inventing a second Portuguese-European region. This is a **mixed-resolution hierarchical exploratory** benchmark, with two Brazilian regional self-report categories and one unspecified Portuguese-European variety. It is not a uniform three-dialect benchmark.

| Output | Parent variety | Contributor groups | Clips | Audio |
|---|---|---:|---:|---:|
| São Paulo state self-report | pt-BR | 24 | 239 | 19.7 min |
| Southern Brazil self-report | pt-BR | 23 | 204 | 17.6 min |
| Portuguese-European, region unspecified | pt-PT | 30 | 220 | 18.3 min |

The raw manifest is local at `.artifacts/data/common_voice_22_0/manifest.hierarchical_mixed.raw.jsonl`. Acquisition evidence is in `results/data/common-voice22-hierarchical-audit.json`. It contains 663 clips and 77 contributor groups, no duplicated record IDs and no overlapping contributor assignments between the Brazilian and Portuguese-European cohorts.

The Brazilian rows are copied from the separately prepared broad regional pool. The additional Portuguese-European cohort is selected from the **same** public release-22 source-subset union: 30 of 46 eligible explicitly `Portuguese (Portugal)` contributor accounts, chosen in deterministic seed-17 hash order. Retain clips of at least three seconds, cap at 30 per selected account, exclude known conflicting national variants and accounts already assigned to the Brazilian cohort. Re-extract from cached original-subset archives; no new network or corpus audio download is required.

Country/parent metadata describe the reference speech category, not a person's citizenship or current location. Brazilian parent assignments follow explicit Brazilian regional self-descriptions; 437 Brazilian clips also explicitly declare the Brasil variant, while six have a missing national variant. None explicitly declares the Portugal variant. Every Portuguese-European clip explicitly declares the Portugal variant. These are source self-reports, not independently verified pronunciation judgments or guarantees of L1 status. Some source accent descriptions report non-native Portuguese or migration; preserve that uncertainty and do not claim native-speaker-only evaluation.

`pt-PT-unspecified` means the cohort has no verified fine regional target. It does not define a new dialect, prove uniform Portuguese-European speech, or establish a detector for Lisbon, Porto or the islands. Original fine accent descriptions are retained locally for auditing but never used as acoustic model inputs or converted into unsupported new target classes.

## Evaluation interpretation

The coordinator must freeze a new contributor-grouped protocol. Report parent pt-BR/pt-PT discrimination and the conditional regional discrimination within the pt-BR branch separately. A single flat three-class score can be supplementary, but it mixes resolution and must carry that qualification. A PT branch with one unspecified output cannot demonstrate fine regional discrimination within Portugal.

All sources in this cohort are Common Voice 22, preventing perfect country-to-corpus identity. It remains read speech with device, contributor and demographic imbalance, and it overlaps the earlier Common Voice release-17 source. It is not an independent external validation corpus. Normalize contributor namespaces and use audio hashes when auditing cross-release overlap; do not describe a repeated source recording as a fresh independent observation.

The original release-17 broad/fine pools and release-22 broad/fine pools remain unchanged. This worker performs acquisition and metadata checks only; no held-out classifier scoring or dialect-quality measurement is represented here.

## Archive integrity

All four acquired release-17 archive SHA-256 values and all three acquired release-22 archive SHA-256 values match the corresponding immutable mirror Git LFS object IDs. [The metadata evidence](../../results/data/mirror-archive-integrity.json) records the exact values. This validates the downloaded converted mirror artifacts. It does not establish byte identity with the original publisher's full compressed dataset, whose archive format differs, or publisher endorsement of an unofficial mirror.
