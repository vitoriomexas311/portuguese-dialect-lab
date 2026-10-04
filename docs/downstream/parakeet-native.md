# Independent ASR architecture: native Parakeet TDT v3

The preferred independent baseline is **NVIDIA Parakeet TDT 0.6B v3**, a FastConformer encoder with a token-and-duration transducer, rather than another Whisper encoder-decoder checkpoint. Its [official model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) supports Portuguese, declares **CC-BY-4.0**, and explicitly links NVIDIA's native runtime. The card notes European Portuguese training relative to many Brazilian Portuguese benchmarks; this motivates variety-specific evaluation without predicting a result.

## Verified local preparation

[NVIDIA/NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp) was pinned to `e790e463b2913cff9f989a3df224c587f14b4c5c`. NVIDIA-authored runtime code is Apache-2.0; bundled components retain their own licenses. Required llama.cpp/ggml was pinned by the project to `bd4f514db14d87fded667787a7a963bfbaa98e89`. The project's own static SentencePiece script built `31646a467d2051eb904e0b45de3a73e91fe1c1e3` locally.

The official Metal-ASR preset was configured with standalone diarization and microphone capture disabled. TTS, NMT, servers, tests and optional language frontends were not enabled. Native compilation completed with **two build workers**, existing Apple clang/Command Line Tools, and CMake/Ninja installed only as local research-venv tools. No shared Torch, Transformers, NumPy or scientific-stack version was changed, and no global Homebrew install was used.

```sh
# From the pinned .artifacts/tools/NeMo-Speech.cpp checkout; add .venv/bin to PATH.
git submodule update --init --depth 1 llama.cpp
JOBS=2 scripts/build_sentencepiece_static.sh
scripts/configure.sh metal-asr \
  -DNEMO_SPEECH_BUILD_DIAR=OFF -DNEMO_SPEECH_BUILD_MIC_CAPTURE=OFF \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0
cmake --build --preset metal-asr --target nemo-speech -j 2
```

Global and transcription help both exited zero without loading a model. Source trees remain unmodified. `results/infrastructure/parakeet-native-build.json` records exact binary/library/dependency hashes and build settings. A compiled Metal backend does **not** establish that this model's graphs execute successfully on the local GPU; an allocated real-clip preflight is still required.

## Official staged checkpoint

The Q8_0 GGUF comes directly from the NVIDIA model repository, pinned at `541d1f99c6b0c3cd0b11a95167540bb8edefd82b`:

- File: `parakeet-tdt-0.6b-v3.q8_0.gguf`, 713,975,456 bytes.
- SHA-256: `e3880d0aaaaf2c308ea2c35016b2b895c423eb3fda924c1b463d1c19b7f4d32e`.
- Local location: `.artifacts/models/parakeet/`; full-file hash verified after staging.

Quantization/runtime differences make this an explicit native-Q8 candidate; published full-precision benchmark accuracy is not assigned to it. No model inference was performed during staging/building. Provenance and timing are in `results/infrastructure/parakeet-staged.json`.

## Adapter contract

`ptdialect.nemo_runtime.transcribe_batch` verifies the source/dependency/binary/model identity and converts complete audio into the same mono 16 kHz PCM16 condition used by the native Whisper candidate. One directory-transcription process loads one recognizer, concurrency one, with dynamic batching and artificial warmup disabled. Each recognition call creates a new OfflineRunner/RecognitionStream in the pinned source, rather than carrying an unrelated recording's decoder state forward.

```sh
python -m ptdialect.nemo_runtime recording.wav \
  --output .artifacts/parakeet-preflight/metal \
  --device metal --threads 4 --timeout-seconds 180
```

The wrapper always provides an existing local model path; it never intentionally activates the CLI's default automatic model download. It requests verbatim ASR, no VAD, external punctuation model, diarization or translation. Undeclared `NEMO_SPEECH_*`/`GGML_*` environment overrides are rejected. The model handles language automatically; no fabricated Portuguese dialect switch or prompt is supplied. Native JSON includes model-provided word timing and confidence; these are not calibrated dialect probabilities.

The runtime logs, parsed per-file outputs, wall time and native process RSS remain local. Metadata proves GPU selection only when a successful process explicitly logs `Using GPU backend: MTL...`; no CPU fallback is silently labeled Metal. Timeouts kill the dedicated process group. Existing run reports cannot be overwritten. Substantial model runs require the coordinator's single-model queue allocation.

Mocked controls passed for directory output-to-input mapping, one shared process, concurrency/warmup/batching settings, GPU-proof/RSS parsing and timeout status. Those checks establish wrapper behavior only, not Portuguese transcription accuracy or actual Metal model execution.

## Qwen fallback feasibility

The [official Qwen3-ASR repository](https://github.com/QwenLM/Qwen3-ASR) also supports Portuguese. Its native-HF 0.6B checkpoint is Apache-2.0 at `Qwen/Qwen3-ASR-0.6B-hf`, revision `7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c`, with approximately 1.565 GB of safetensor weights. The original `qwen-asr` package currently pins Transformers 4.57.6, matching this study's version, but also pulls web/demo and multilingual tokenization extras. If needed, use an isolated environment and CPU float32 inference; CUDA/FlashAttention and the failed Torch MPS path must not be assumed usable on this Mac. No Qwen stack installation or model execution was necessary once native Parakeet built successfully; it remains a documented fallback, not a completed baseline.

## Allocated real-clip infrastructure probe

The official Q8_0 Parakeet model subsequently completed the same predeclared **5.125-second VoxForge infrastructure clip** used for native Whisper preflights. The process exited zero, produced its requested structured output, took **32.216 seconds** including cold native/Metal initialization, and reported **269,287,424 bytes** of macOS native-process peak RSS. This single cold sample establishes no steady-state throughput. RSS does not isolate GPU memory or account for all unified/mapped allocations.

The log explicitly reports `[asr] model=... head=tdt backend=MTL0`. In pinned `src/asr/recognizer.cpp` lines 233–236, this summary is derived from `bm_->gpu_backend_handle()` and `ggml_backend_name(gpu)`, with `CPU` printed only when the GPU handle is null. Together with successful processing, it establishes selected native Metal execution.

The initial Python proof parser conservatively returned false because it expected the separate low-level verbose `Using GPU backend` format. The parser now accepts the legitimate source-backed ASR summary as well. Regression controls reject device-enumeration or requested-device messages as proof. The original local run report/log remain unchanged; `results/infrastructure/parakeet-metal-probe.json` records the initial parser flag, source audit and corrected derived proof. No model rerun or CPU fallback was needed.

No WER, dialect or translation accuracy was computed, no raw transcript/reference text was committed, and no sealed CoVoST sample was used. The process exited and its compute allocation was released before further model work.
