# Private CORDIAL feasibility pilot

Protocol `cordial-private-pilot-v1`, declared before audio transfers. This is a bounded data/alignment feasibility experiment. It is not dialect-detector training, ASR-quality evaluation, human-validated speaker isolation or a completed new primary benchmark.

## Initial allocation and source rules

The coordinator authorizes four original public MP3 excerpts, two from each conservative Cintra mainland group, using ALEPG only. Original source audio is limited to **50 decimal MB** and preferably at most eight minutes. Four distinct participant-plus-recording-track components and four distinct localities are required. No login, source mirroring workaround or real-world alias/identity investigation is permitted.

Use the original XML and the cited crosswalk in [CORDIAL_ALIGNMENT_PLAN.md](CORDIAL_ALIGNMENT_PLAN.md). Build participant/track components across the complete eligible mainland ALEPG metadata before selecting excerpts. Prefer completely clean source excerpts: no overlap markers, inaudible/reconstructed/broken material, unresolved roles or transcribed digits requiring invented verbal expansion. Each selected excerpt must contain at least one explicitly annotated informant turn with at least 12 lexical words.

Choose two distinct locality/component excerpts per group by smallest positive original recording-interval estimate, breaking ties by seed-42 hashes. This predeclared duration-based choice is for a tiny alignment pilot, not a representative dialect test sample. Actual audio header duration is measured only after transfer; an estimate is never reported as measured duration.

## Full ordered alignment references

Local preparation preserves every ordered turn with its role and source-token correspondence. Informant target eligibility does **not** remove interviewer text from the alignment timeline. Keep the source token's original surface, including contracted parent tokens; do not duplicate analytic `dtok` children or substitute normalized syntactic text. Remove leading `INF`/`INQ` annotation labels and nonlexical event descriptions from the model reference, while preserving their source metadata.

Mechanical lowercase, Unicode-NFC and punctuation handling is recorded separately from original text. Unsupported letters/numerals must trigger explicit review during alignment; do not regenerate a transcript or silently use an ASR hypothesis as the supplied reference. Full source transcripts, aliases, recording references, selected excerpt identifiers, audio paths and checksums remain in private local artifacts. Git receives aggregate observations only.

## Model staging and execution separation

The permitted checkpoint is `jonatasgrosman/wav2vec2-large-xlsr-53-portuguese` at revision `634ac655299bcdc46c83bc01da9bab52d2987e4f`. Its public card declares Apache-2.0. Stage at most **1.3 decimal GB** of pinned files, verifying the supplied Git LFS weight hash. Staging reads bytes only: it never instantiates, loads or executes the model.

**No model inference is authorized until a separate coordinator allocation.** Keep the active campaign's torch 2.15 environment intact. Any extra package installation must be isolated or use `--no-deps` without an ML downgrade. The planned alignment engine is `ctc-segmentation` 1.7.5; alignment code, when allocated, must emit only unvalidated candidate informant spans with explicit log-confidence, rejected overlap/short/uncertain boundaries and an inward safety margin. Forced alignment uses supplied text and must never be counted as a Dxx detector trial or an ASR-accuracy result.

```sh
python -m ptdialect.cordial_pilot prepare \
  --xml-zip /absolute/path/.artifacts/data/cordial_sin/XML_corpus.zip \
  --output-dir /absolute/path/.artifacts/data/cordial_pilot

python -m ptdialect.cordial_pilot stage-model \
  --model-dir /absolute/path/.artifacts/models/cordial-ctc-portuguese
```

Both commands are acquisition/staging only. Original XML/audio and existing detection benchmarks are immutable inputs. The private `pilot.local.json` is not a training manifest and is not consumed by current detector quality scores.

## Permission and status discipline

CORDIAL's CC BY-NC-ND 4.0 license permits noncommercial private creation/reproduction of adapted material under section 2(a)(1)(B), while restricting sharing. This allocation remains private research: no source audio, full transcripts, aligned crops or corpus-derived weights are committed or redistributed. Primary-data status remains **blocked pending alignment plus human boundary/role QC**. An automatic span can be a feasibility artifact even when it is unsuitable for training.

## Observed preparation results

Acquisition followed protocol commit `6e8893a`; deterministic component keys were corrected in `21af2a6` before the completed preparation. The initial audio guard incorrectly required mono originals and stopped on the first valid stereo MP3. Commit `c0d5504` corrected that guard to preserve and record original channels. Preparation then completed with the same metadata-selected excerpts; no audio was rewritten or converted.

| Observation | Actual result |
|---|---:|
| Original excerpts | 4, two per conservative group |
| Distinct participant/track components and localities | 4 of each |
| Source-interval estimate | 185.00 seconds |
| Measured original header duration | 196.07 seconds |
| Original MP3 bytes | 2,201,650 |
| Original channel count | All four stereo |
| Ordered reference turns | 14 informant, 12 interviewer |
| Reference lexical words | 401 informant, 99 interviewer |
| Eligible clean informant target turns | 9 |
| Unsupported literal CTC characters | 0 |
| Pinned checkpoint files staged | 1,262,130,314 bytes |
| Model loading or inference | **Not run** |
| Human boundary/role QC | **Not performed** |

All original audio headers were readable, and the original XML archive checksum remained unchanged. The strict whole-excerpt metadata filter produced 38 eligible excerpts before selection: five northern and 33 central-southern. This large imbalance and the duration-minimizing selection make the pilot unsuitable as a representative dialect sample.

Pinned weights match the public checkpoint's Git LFS object hash. Model metadata and original audio checksums are recorded locally, together with full ordered references and provenance. The literal-vocabulary check imported no speech model and found no unsupported symbols. A separate negative check confirmed that an unallocated alignment call rejects **before ML imports or input file access**.

The [checkpoint](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-portuguese/tree/634ac655299bcdc46c83bc01da9bab52d2987e4f) and [official corpus download page](https://corpora.ugr.es/synapse/index.php?action=downloads) remain the source references. These are acquisition/provenance observations, not measured alignment quality.

## Guarded adapter and next allocation

The implemented adapter requires both `--allocated-run` and a nonempty `--allocation-tag`. These flags record a coordinator allocation; they do not grant one automatically. It requires exactly `ctc-segmentation` 1.7.5, verifies all staged checkpoint files and each original audio checksum, and uses CPU float32 with four threads. Original stereo audio remains unchanged; only the future inference array is downmixed and resampled to 16 kHz.

CTC windows are at most 20 seconds with one second of overlap, reduced from the initial 30-second implementation before any speech-model run. The adapter checks that center-window ownership covers the expected global emission frame grid exactly once. It keeps every nonempty supplied reference turn, including interviewers, and never generates a replacement ASR hypothesis. Candidate gates reject nonfinite/out-of-range times, source uncertainty, overlapping or unresolved neighboring turn boundaries and intervals shorter than three seconds after a 0.25-second inward margin. Retained intervals are capped at ten seconds. The default log-confidence threshold of −2.0 is **unvalidated**.

Only private interval metadata is emitted. Cropped candidates have `text: null`: their separately retained whole-turn reference may contain words outside the crop and must not become an ASR scoring reference. A completed API call or accepted candidate gate would still leave primary-data status blocked pending human role and boundary QC.

After a separately recorded allocation and isolated dependency preparation:

```sh
python -m ptdialect.cordial_pilot align \
  --pilot /absolute/path/.artifacts/data/cordial_pilot/pilot.local.json \
  --model-dir /absolute/path/.artifacts/models/cordial-ctc-portuguese \
  --output-dir /absolute/path/.artifacts/data/cordial_pilot_alignment \
  --allocation-tag COORDINATOR_ALLOCATION_IDENTIFIER \
  --allocated-run
```

This four-excerpt preparation supersedes the broader eight-excerpt proposal in the research plan for the initial bounded prototype only. No successful alignment, native-speaker purity, new detector coverage or new primary benchmark is inferred from the operations completed so far.

## Optional dependency and synthetic API control

The optional [requirements-cordial.txt](../../requirements-cordial.txt) pins `ctc-segmentation` 1.7.5 and its [PyPI source-distribution](https://pypi.org/project/ctc-segmentation/1.7.5/) SHA256. Installation used `uv pip install --no-deps --require-hashes` with default isolated build dependencies against the existing Python 3.11 environment. Installed package metadata and its included license identify the [official project's Apache-2.0 code](https://github.com/lumaku/ctc-segmentation/tree/v1.7.5).

Complete package snapshots before and after installation showed **one addition (`ctc_segmentation` 1.7.5), zero removals and zero version changes**. Build tools were not added to the main environment. These core versions stayed identical:

| Package | Before = after |
|---|---|
| torch | 2.15.0 |
| transformers | 4.57.6 |
| numpy | 2.4.6 |
| scipy | 1.17.1 |
| soundfile | 0.14.0 |
| tokenizers | 0.22.2 |
| safetensors | 0.8.0 |

The `synthetic-control` command then ran the three alignment API functions on a constructed 16-symbol log-probability matrix, with two supplied two-token sequences. It read **no natural audio** and imported **no torch or transformers**. Both cases returned two finite in-range `(begin, end, log-confidence)` triples:

| Constructed case | Log-confidence 5th / 50th / 95th percentile | Accepted / rejected by −2.0 gate |
|---|---|---|
| High signal | −0.015 / −0.015 / −0.015 | 2 / 0 |
| Uniform low signal | −2.738 / −2.426 / −2.114 | 0 / 2 |

This confirms the installed API's return format and the mechanical confidence-rejection path. Two synthetic sequences cannot calibrate a speech threshold, measure timing accuracy or establish speaker-role purity. At completion of this synthetic control, actual speech-model loading/inference had **not run**. The CORDIAL source remains outside every detector/ASR quality score after the separately allocated experiment below as well.

## Allocated speech-alignment result

After preparation and dependency control, the coordinator explicitly allocated one CPU-only run with four threads, an external 300-second watchdog and a 10 GiB sampled RSS guard. The adapter retained its stricter 8 GiB process-RSS guard after each acoustic window. The integrated alignment module was `4b182bf`; the checkout had advanced to `482650e` with **no module difference**. No additional source/model download occurred.

The process completed successfully in **28.66 seconds external wall time**, including Python/package startup. The alignment timer reported 23.38 seconds for 196.07 seconds of resampled working audio, real-time factor 0.119. Peak RSS sampled every 0.5 seconds was 2,955,132,928 bytes (2.75 GiB); this sampled value is not a guaranteed capture of the instantaneous peak. Compute was released immediately after exit.

| Machine result | Northern | Central-southern | Total |
|---|---:|---:|---:|
| Eligible informant target turns | 7 | 2 | 9 |
| Rejected below unvalidated −2.0 confidence gate | 5 | 2 | 7 |
| Candidate spans surviving automated gates | 2 | 0 | 2 |
| Candidate seconds after inward margins/cap | 14.28 | 0.00 | 14.28 |

The two candidates come from two distinct participant/track components. All 26 supplied reference turns received finite, positive, in-range turn intervals; zero adjacent aligned-turn overlaps were observed. These arithmetic checks do **not** establish accurate timestamps, absence of interviewer speech inside a span, or faithful transcript correspondence. The seven rejected targets failed the confidence gate; no target was rejected for a later boundary gate. That ordering must not be reported as independent evidence that every rejected target had a good boundary.

Across all 26 turns, the 5th/50th/95th percentile log-confidences were −4.115/−2.390/−0.739. Across the nine eligible targets they were −5.004/−2.625/−1.232, using linear interpolation at index `(n−1)q`. These are alignment scores from supplied text, not calibrated probabilities or dialect-quality scores. The small, unequal target counts and duration-selected excerpts cannot support a regional performance comparison.

Aggregate machine evidence is in [cordial-pilot.json](../../results/data/cordial-pilot.json). Full transcripts, original source references, raw turn timings, spans, per-source checksums and logs remain private. No derived clip or new primary manifest was exported, no dialect detector was trained and no ASR WER was calculated. The only runtime message was the model library's `torch_dtype` deprecation notice; exit status was zero.

**The experiment establishes bounded runtime/API feasibility only.** It failed to yield even candidate coverage of both groups under the predeclared gate. Do not lower the gate after inspecting these outcomes and call the same pilot validated. The next substantive step is Portuguese-proficient human review of reference reconstruction, audio channel treatment, role purity and boundaries, followed by a separately allocated alignment comparator or revised protocol if needed. Primary data remains blocked pending that QC and the unchanged speaker/minute thresholds.
