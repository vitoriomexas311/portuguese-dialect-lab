# Pinned native ASR development comparison

Preparation is static: no speech/translation model was loaded and no new quality score was measured while creating this queue. Execution requires the coordinator's exclusive compute allocation. `native_quality_queue prepare` hashes staged weights, binaries, libraries, source files and manifests; native adapter constructors perform identity validation without starting a model process. The committed queue records those identities and scientific package versions. Changed inputs require an explicit new queue version.

## Fixed cohorts and candidates

`configs/native-asr-dev.v1.json` fixes eight generic transcription jobs. Sampling is exactly `asr_study`: canonical development rows only, whole files between 3 and 10 seconds, seed 42 speaker round-robin, maximum 50 clips per label. The sampling list digest is fixed before any prediction. Reference transcripts are existing corpus annotations and accent labels are self-reports, not independent expert dialect adjudications.

| Cohort | Canonical manifest | Clips | Speakers | Audio |
|---|---|---:|---:|---:|
| National | `.artifacts/data/benchmark.jsonl` | 78 | 18 | 374.508 s |
| Five regions | `.artifacts/data/benchmark-regional.jsonl` | 142 | 13 | 651.060 s |

National development coverage is pt-BR 50 clips/12 speakers and pt-PT 28 clips/6 speakers. Five-region coverage is interior São Paulo 21/2, Minas Gerais 41/3, Nordeste 16/3, Rio de Janeiro 40/3, São Paulo city 24/2 (clips/speakers). Two or three development speakers per regional class make selection and uncertainty fragile; many clips do not create many independent speakers. Neither cohort covers worldwide Portuguese dialects.

| Candidate | Exact checkpoint/source | Decode | License |
|---|---|---|---|
| whisper.cpp small | ggerganov/whisper.cpp `5359861c739e955e79d9a303bcbc70fb988958b1`; model SHA in plan | Portuguese transcription, beam 5, temperature 0, no fallback | MIT conversion/runtime |
| whisper.cpp medium | same conversion revision; distinct medium SHA | same | MIT |
| whisper.cpp large-v3 | same revision; unquantized full model SHA `64d182b440b98d5203c4f9bd541544d84c605196c4f7b845dfa11fb23594d1e2` | same | MIT |
| NeMo-Speech.cpp Parakeet TDT v3 | nvidia/parakeet-tdt-0.6b-v3 `541d1f99c6b0c3cd0b11a95167540bb8edefd82b`; official Q8_0 SHA `e3880d0aaaaf2c308ea2c35016b2b895c423eb3fda924c1b463d1c19b7f4d32e` | native offline TDT, concurrency 1, no batching/warmup/beam/prompt/translation | CC-BY-4.0 weights; Apache-2.0 runtime plus third-party terms |

The source pins are whisper.cpp `197887742188b0ca0368e350b6815e57a80e1375` and NeMo-Speech.cpp `e790e463b2913cff9f989a3df224c587f14b4c5c`, with exact executable and dependent-library hashes in the plan. The [pinned conversion card](https://huggingface.co/ggerganov/whisper.cpp/blob/5359861c739e955e79d9a303bcbc70fb988958b1/README.md) declares MIT. The [official Parakeet checkpoint card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3/blob/541d1f99c6b0c3cd0b11a95167540bb8edefd82b/README.md) covers Portuguese and declares CC-BY-4.0; its published baseline quality is not automatically the quality of this native Q8 decode. Keep attribution and conversion/runtime conditions distinct. Qwen ASR is a separately prepared experimental candidate, outside this four-candidate queue.

Small, medium and Parakeet already have successful single-clip native Metal infrastructure probes. Large-v3 has only download/hash evidence. Before its first full quality job, the coordinator should allocate one real VoxForge infrastructure clip with beam 5 and timeout 180 s; preserve exact runtime/model/device/RSS evidence. Loading inside 16 GB and actual Metal execution must be observed; a failed large-v3 run must remain failed, not silently become medium, quantized weights or CPU.

## Reproducer and execution checks

Run only one line at a time, from the integrated main repository, after allocation. Every invocation runs exactly one declared job and exits. A local exclusive lock rejects overlapping jobs launched through this driver; it is a coordination aid and does not prevent someone launching another program independently.

```sh
PYTHONPATH=src .venv/bin/python -m ptdialect.native_quality_queue run configs/native-asr-dev.v1.json national-small
PYTHONPATH=src .venv/bin/python -m ptdialect.native_quality_queue run configs/native-asr-dev.v1.json fine5-small
PYTHONPATH=src .venv/bin/python -m ptdialect.native_quality_queue run configs/native-asr-dev.v1.json national-medium
PYTHONPATH=src .venv/bin/python -m ptdialect.native_quality_queue run configs/native-asr-dev.v1.json fine5-medium
PYTHONPATH=src .venv/bin/python -m ptdialect.native_quality_queue run configs/native-asr-dev.v1.json national-large-v3
PYTHONPATH=src .venv/bin/python -m ptdialect.native_quality_queue run configs/native-asr-dev.v1.json fine5-large-v3
PYTHONPATH=src .venv/bin/python -m ptdialect.native_quality_queue run configs/native-asr-dev.v1.json national-parakeet
PYTHONPATH=src .venv/bin/python -m ptdialect.native_quality_queue run configs/native-asr-dev.v1.json fine5-parakeet
```

The driver requires its plan's bytes to match committed HEAD, the same source and package versions, byte-identical canonical manifest and sampling identity, actual selected audio checksums/header durations, clean pinned native source, model hashes and exact executable/library hashes. Segment records cannot silently use whole-file audio/references. Each generic job has one native subprocess/model context, four CPU helper threads, and a 3600 s native batch timeout. The timeout helper kills its complete process group on expiry. Public job envelopes under `results/asr-queue/` link the underlying `results/asr/` scientific report; private predictions and native logs remain under `.artifacts/asr-studies/`. Preserve each job's evidence in a granular commit before proceeding. A completed study must also prove actual Metal execution, match the expected model/build and selected cohort, and contain reference-backed metrics. Failed proof or drift is a failed job, never an accepted fallback.

The queue can be reproduced statically with the same `prepare` command into a **new** output filename, then reviewed and committed. Do not overwrite an executed plan or rebuild source/weights in place to make its guards pass.

## Metrics, uncertainty and timing

Primary selection metric is normalized WER computed by pooling errors/words within each speaker, averaging speakers within each reference label, then averaging labels. Lower is better; insertion-heavy WER may exceed 1. Corpus normalized WER/CER and raw WER are secondary. Use paired saved-prediction comparisons through `ptdialect.downstream_comparison` with speaker-cluster percentile bootstrap intervals stratified by reference-label set, seed 42 and 1000 resamples. Compare matched utterances/references only. Development selection among several candidates is adaptive and its confidence intervals do not correct that selection bias; freeze the recipe before any final test.

`native_subprocess_seconds` includes cold model/context loading plus all serial native inference in the batch, with PCM16 preprocessing and hash verification excluded. Whole study wall time includes preprocessing and driver work. Native peak RSS comes from macOS `time -l`, not Python-host memory or an isolated GPU allocation. First/warm system cache effects are not controlled; an earlier one-clip probe is not steady-state throughput. Native JSON timing fields are informative but must not be mixed with process wall as if scopes were equal. There is no native hypothesis cache in this study runner; the separate Torch screening caches do not substitute for these native candidate outputs. Native processes exit before any text translator is loaded.

The paired comparison CLI takes two private `predictions.jsonl` files and a fresh metadata-only output path. The root-owned `routing_study` can replay generic hypotheses for a hard router without new ASR decoding; this measures quality, not model-switching latency, and route selection on the same development speakers carries optimism.

## Conditioning follows generic baselines

Choose the Whisper candidate using the generic development comparison, then freeze its identity before testing prompt conditions. `configs/native-prompts-national.v1.json` and `configs/native-prompts-fine5.v1.json` are explicit natural-language prompt maps. The five-region names follow the existing documented corpus self-report mapping (including city versus interior São Paulo). They are text hints, not pretrained dialect tokens or evidence of 30-dialect coverage. Generic decoding remains the control.

Run generic, predicted, oracle and wrong-label controls on exactly the same eligible development IDs. Oracle and cyclic wrong-label conditions intentionally use reference labels and are diagnostic bounds, never deployable inputs. The predicted map must be created **later** by the frozen chosen detector from audio/inference features only, with detector artifact/training/pins and prediction-map digest recorded. This preparation creates no predicted map. Never copy reference labels into a predicted map. Missing predictions are errors; unsupported/abstained labels use generic ASR. No selected detector exists merely because a prompt-map file exists.

After that provenance exists, explicit commands can use `asr_study --condition predicted --prompt-file ... --prediction-file ...` and the separate oracle/wrong controls. A versioned conditioning queue must record selected model, prompt digest, detector artifact digest and prediction-map digest before execution; this baseline driver intentionally executes generic jobs only. Select a conditioning/route policy only if reference-backed development evidence helps; generic ASR remains valid when it does not.

## Provisional human-reference translation pilot

A custodian-created `.artifacts/data/covost2/manifest.translation-dev.jsonl` must contain exactly the 50 previously assigned development rows and no sealed-test row. Passing the full 150-row study manifest to `asr_study` would load the sealed 100 English references even with `--split dev`, because the function reads the supplied file. This queue never opens that full file. The original official-test 150 manifest and internal study partition remain byte-unchanged.

`native_quality_queue prepare-translation NEW_PLAN.json DEV_ONLY_MANIFEST.jsonl` prepares four provisional generic 50-dev jobs: medium and unquantized large-v3, each as Portuguese ASR→OPUS-MT English and direct non-turbo speech→English. It requires 50 eligible dev-only aligned clips with existing verified human English provenance. OPUS is pinned to `Helsinki-NLP/opus-mt-ROMANCE-en` revision `e9ca9975e3972afd80732f08ce01d3a1339f47f8`; model metadata resolution is allowed during preparation, but weights/MT decoding/scoring wait for allocation. `asr_study --translator-revision` enforces the actual loaded revision. No translator loads before native ASR exits. Direct ST does not apply a Portuguese text translator again.

These medium/large choices are provisional comparisons; if another generic ASR baseline wins, add its cascade explicitly to a new committed pilot plan rather than pretending medium is the selected global ASR. Use chrF++ as primary English development metric, SacreBLEU as secondary and runtime only for exact metric ties, following the predeclared study protocol. All selection occurs on these 50 dev references. Freeze model/runtime/prompt/route/translator identities in a committed selection record before the sealed 100 test. This preparation neither accesses those 100 English references nor claims English translation accuracy.
