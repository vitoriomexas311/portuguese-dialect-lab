# Acquired data and benchmark construction

The acquisition worker prepares raw pools and source evidence. The coordinator freezes eligibility, train/development/test grouping, sampling and evaluation. No scored model result is produced by this worker.

## Actual local pools

| Pool | Clips | Contributor groups | Duration | Role |
|---|---:|---:|---:|---|
| Common Voice 17 pt-BR | 706 | 58 | 56.8 min | Broad self-reported variety candidate |
| Common Voice 17 pt-PT | 319 | 29 | 25.1 min | Broad self-reported variety candidate |
| Regional: Carioca | 160 | 16 | 12.2 min | Exploratory only |
| Regional: Mineiro | 123 | 13 | 9.0 min | Exploratory only |
| Regional: Paulistano | 106 | 8 | 9.2 min | Exploratory only |
| Regional: interior São Paulo | 121 | 10 | 10.3 min | Exploratory only |
| Regional: Nordestino | 147 | 15 | 11.3 min | Exploratory only |
| VoxForge pt-BR | 3,091 | 102 | 183.3 min | Separate-source challenge, GPL track |
| VoxForge pt-PT | 109 | 5 | 6.7 min | Small separate-source challenge; insufficient primary support |

These are acquisition counts, before coordinator split/quality filters. Contributor accounts are grouping proxies, not verified unique humans. Regional counts differ from raw description totals because the selected pool requires clips of at least three seconds and excludes accounts with contradictory selected regional labels. Broad and regional manifests overlap in some audio/contributors; they must not be concatenated and treated as independent observations.

Detailed metadata-only findings are in `results/data/`. Raw audio, raw metadata, reference transcripts, contributor IDs, per-archive original license files and manifests remain under the shared `.artifacts/data/` directory and are never committed.

## Broad variety pool

From historical release-17 validated Portuguese metadata, retain every eligible explicitly pt-PT contributor, select up to 58 pt-BR contributors by deterministic SHA-256 ordering with seed 17, and cap each contributor at 30 clips in that same deterministic order. Require supplied clip duration of at least three seconds and nonempty contributor ID. Exclude accounts with conflicting explicit national variants. Missing variant labels remain missing; do not infer them from accents, text or model predictions.

This produces a **two-variety benchmark**, not regional or worldwide dialect coverage. Contributor imbalance and read-speech/domain limits remain material. Both labels come from the same corpus, avoiding the extreme confound of assigning every Portuguese-European example to one dataset and every Brazilian example to another. Account behavior, device and prompt distributions can still correlate with labels.

Source durations are retained precisely. A maximum ten-second model input is a crop condition; it does not mean every utterance contains ten seconds of speech. Do not pad or concatenate clips and then claim their natural durations were ten seconds. The coordinator reports actual input durations and its crop policy.

## Five regional self-report categories

`results/data/common-voice-regional-audit.json` contains the exact reviewed strings, contributor-union counts, and normalization rationale. The executable regional pool uses only these five categories:

- Carioca → `pt-BR-rio_janeiro`.
- Mineiro/explicit Minas Gerais synonyms → `pt-BR-minas_gerais`.
- Paulistano/explicit São Paulo **city** synonyms → `pt-BR-sao_paulo`.
- Explicit interior São Paulo descriptions → `pt-BR-interior_sp`.
- Explicit Nordestino/Nordeste self-descriptions → `pt-BR-nordeste`.

These are self-reported regional categories with unequal geographic scope. Mineiro is broader than Belo Horizonte; Nordestino is a macroregion rather than a single local dialect. Interior São Paulo covers a heterogeneous speech area. The classification experiment tests recovery of the recorded categories, not a universal linguistic partition.

Unspecified `Paulista` is not merged into `Paulistano`: the former can refer to the state and overlaps both city and interior. Mixed descriptions such as Carioca/Mineiro, migrated/hybrid descriptions, vague claims of a neutral accent, generic native-language descriptions, foreign-language labels, and contradictory combinations remain excluded. Do not use substring matching to invent a confident class for them.

Require at least three-second clips, cap each account at 20 clips, keep original self-report strings locally, and exclude contributor accounts that map to more than one selected category. Preserve national parent `pt-BR` and country `BR` as reference metadata, never as model input. The coordinator creates grouped splits before any segmentation. Because no selected category has 20 contributors, every result remains explicitly **exploratory** even if its accuracy is high. Do not relax the primary gate after observing this dataset.

## Leakage and provenance checks required before scoring

1. Group all recordings of one contributor together. Common Voice does not supply trustworthy session identifiers here; setting its conservative recording group equal to contributor prevents sessions from crossing partitions without claiming that session metadata were available.
2. For VoxForge, group normalized user accounts across submission archives and retain original archive/session groups. An anonymous submission cannot establish an independent speaker.
3. Detect identical audio hashes across records and across partitions. Unchanged duplicate recordings may occur in multiple datasets or submissions. Investigate duplicates without identifying real-world individuals.
4. Keep all reference labels, original accent strings, demographics, transcripts, corpus filenames and speaker IDs out of acoustic feature inputs. Only audio identity may be used for cache lookup.
5. Freeze test groups and keep them outside model selection and active-learning queries. Reference text used for ASR scoring is not a dialect-detection feature unless a separately declared text-based method explicitly transcribes audio at inference time.
6. Report corpus composition, speakers and confidence intervals as well as clip counts. A prolific contributor cannot dominate an apparently enormous regional sample.

## Reproduction

Use the repository's pinned environment and the integrated source commit. Acquisition itself uses Python's standard library.

```sh
python -m ptdialect.data common-voice-historical \
  --root /absolute/path/to/.artifacts/data \
  --evidence results/data/common-voice-acquisition-audit.json \
  --br-speakers 58 --clips-per-speaker 30 --min-duration 3 --limit-gb 7

python -m ptdialect.data common-voice-regional \
  --root /absolute/path/to/.artifacts/data \
  --mapping-evidence results/data/common-voice-regional-audit.json \
  --evidence results/data/common-voice-regional-acquisition-audit.json \
  --clips-per-speaker 20 --min-duration 3

python -m ptdialect.data voxforge \
  --root /absolute/path/to/.artifacts/data \
  --evidence results/data/voxforge-audit.json --workers 6 --limit-gb 4
```

The historical acquisition decision is documented in [COMMON_VOICE_HISTORICAL_BASIS.md](COMMON_VOICE_HISTORICAL_BASIS.md). Completed archives are cached; interrupted transfers retain partial files and use HTTP ranges when supported. A server ignoring Range causes a full restart. Aggregate acquisition writes use a thread-safe byte budget. Controlled local HTTP checks cover range resumption, ignored ranges and concurrent budget exhaustion; their results are recorded separately from speech experiments.

The four Common Voice validated archives total 4,264,828,416 bytes. Only selected clips are extracted; regional re-extraction uses cached shards and allows at most one additional GiB. No full-corpus extraction, cloud transfer, authentication, paid service or speech-model compute is part of acquisition.

## Further data needs

The present result leaves the worldwide fine-grained objective open. To promote regional targets, acquire additional permission-cleared independent speakers with explicit dialect/self-report provenance, representative recording domains and reliable groups. New verified labels must come from legitimate corpus annotations or qualified review; a model's predicted accent is not ground truth. The small VoxForge pt-PT population cannot be enlarged by counting its sessions as new speakers. A speaker-annotated European Portuguese corpus such as [FalAR](https://huggingface.co/datasets/inesc-id/FalAR) may support an additional source challenge, but pairing it alone with Brazilian speech from another corpus would primarily test source differences.
