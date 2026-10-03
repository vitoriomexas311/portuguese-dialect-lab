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

Observed acquisition/staging results are added only after the code/protocol commit and actual operations. No successful alignment, native-speaker purity or detector coverage is inferred from a download or API return.
