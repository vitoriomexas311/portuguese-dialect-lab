# Explicit native Whisper runtime candidate

The official [whisper.cpp](https://github.com/ggml-org/whisper.cpp) source was cloned and built locally at **197887742188b0ca0368e350b6815e57a80e1375** (1.9.6-dev). This is a separate runtime candidate, not an invisible replacement for Transformers hypotheses used to train a detector. Runtime, numerical precision, preprocessing, decoding and quantization can change predictions and must be evaluated explicitly.

## Verified build

The local executable is `.artifacts/tools/whisper.cpp/build/bin/whisper-cli`. Apple clang 16 and the existing macOS Command Line Tools SDK were sufficient; no full Xcode or iOS setup was installed. CMake 4.5.1 was installed only in the research Python virtual environment. Configuration and a two-worker build completed successfully; `--help` ran without loading a model.

```sh
.venv/bin/cmake -S .artifacts/tools/whisper.cpp -B .artifacts/tools/whisper.cpp/build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0 \
  -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON \
  -DWHISPER_COREML=OFF -DWHISPER_CURL=OFF \
  -DWHISPER_BUILD_SERVER=OFF -DWHISPER_BUILD_TESTS=OFF
.venv/bin/cmake --build .artifacts/tools/whisper.cpp/build --target whisper-cli -j 2
```

The build includes CPU/Apple Accelerate and native Metal backends with embedded shader sources. Native Metal does not use the failing PyTorch MPSNDArray path. **Successful compilation is not GPU-inference validation.** A real one-clip inference must pass before scaling. Build metadata records the source revision, executable/shared-library SHA-256 hashes and relevant CMake settings in `results/infrastructure/whisper-cpp-build.json`.

The third-party repository's AGENTS.md contributor policy was read. Its source was not edited, committed, pushed or submitted upstream; only ignored local build artifacts were generated.

## Pinned converted weights

The project's [official download script](https://github.com/ggml-org/whisper.cpp/blob/197887742188b0ca0368e350b6815e57a80e1375/models/download-ggml-model.sh) points to `ggerganov/whisper.cpp`. We pin that conversion repository at **5359861c739e955e79d9a303bcbc70fb988958b1**, whose model card declares MIT. Exact sizes and publisher LFS SHA-256 values for six Portuguese-capable variants are in `results/infrastructure/whisper-cpp-models.json`. The Python wrapper verifies the complete downloaded file against those audited hashes.

Available candidates are small, medium, medium-q5_0, large-v3, large-v3-q5_0 and large-v3-turbo. Unquantized medium is about 1.53 GB and large-v3 about 3.10 GB; q5_0 variants are approximately 0.54 GB and 1.08 GB. Quantized versions are separate accuracy/runtime candidates. English-only checkpoints are excluded. Turbo is rejected for direct speech→English translation because it was not trained for that task.

```sh
python -m ptdialect.cpp_runtime download-model small
python -m ptdialect.cpp_runtime audit-build
python -m ptdialect.cpp_runtime transcribe recording.wav \
  --output .artifacts/native-smoke/small-metal --model small --device metal \
  --beam-size 1 --threads 4 --timeout-seconds 300
```

Model downloads and model runs are explicit actions; the transcription wrapper never downloads weights implicitly. Substantial model inference still requires the coordinator's compute allocation.

## Batch behavior and evidence

`transcribe_batch(audio_paths, output_dir, ...)` converts full inputs into mono 16 kHz PCM16 WAV, then passes all files to a **single native process/model context** using repeated input/output flags. The pinned source defaults to clearing prior textual context on each full-inference call; unrelated clips do not become prompts for the next recording. No reference text or label is passed to the decoder. A supplied prompt is an explicit experiment argument.

Default decoding uses Portuguese, beam size five, best-of five, temperature zero, no temperature fallback, one process and four CPU threads. The one-clip infrastructure command above uses beam one for feasibility only. The direct speech-translation variant adds `--task translate` and must use a non-turbo checkpoint. Flash attention follows the pinned executable's default and should be named in comparative reports rather than assumed identical to another runtime.

Local reports contain runtime/model hashes, conversion condition, decoding settings, input/PCM hashes, parsed native segment output and subprocess timing. Timing includes native model loading and all batch inference, excluding preprocessing/hash verification; it is not encoder-only latency. Native stdout/stderr stay local. A successful requested Metal run counts as Metal-selected only when the log explicitly reports `whisper_backend_init_gpu: using MTL... backend`; device enumeration alone is insufficient. This does not measure the fraction of operations offloaded.

A nonzero native exit, missing prediction files or timeout leaves a failed/timed-out report, never fabricated transcripts or success. One native context runs at a time; CPU fallback must be recorded as a separate candidate. Outputs may contain transcript text, so keep runtime run directories under `.artifacts/` rather than committing them.

Validation before actual inference: native build/help completed; six file hashes matched maintainer LFS metadata; mocked subprocess controls exercised single-batch invocation, full PCM conversion, timeout status, turbo rejection and prevention of false GPU claims. These checks establish infrastructure behavior only. No actual dialect, ASR, translation accuracy or Metal throughput is claimed by adding this candidate.

Small and unquantized medium weights were subsequently staged under `.artifacts/models/whisper.cpp/`; both complete file hashes matched the pinned maintainer values. `whisper-cpp-staged.json` records the staging action. No inference was performed during staging. Later wrapper controls also verified native-process RSS parsing and killed a dedicated non-model subprocess group on timeout, preventing the timing wrapper from leaving an orphan model process. Actual Metal/model feasibility remains pending its allocated one-clip run.

## Allocated real-clip Metal infrastructure probes

Both probes used the same predeclared 5.125-second VoxForge infrastructure recording, Portuguese transcription, beam one and four threads. They did not use a sealed CoVoST recording, and no WER or translation metric was computed.

| Model | Native process | Wall including initialization | Native peak RSS | Explicit backend |
|---|---|---:|---:|---|
| Small, unquantized conversion | exit 0 | 23.307 s | 805,978,112 bytes | MTL0, Apple M1 |
| Medium, unquantized conversion | exit 0 | 3.055 s | 1,200,259,072 bytes | MTL0, Apple M1 |

Small's first native reported inference total was 1.324 seconds while whole-process wall time was 23.307 seconds, indicating substantial initialization outside the internal total. Medium ran afterward and reused the system's warmed environment; this is not a controlled small-versus-medium speed comparison. Its whole-process RTF was 0.596 on this single short clip. Neither number establishes steady-state batch throughput or general model accuracy.

The explicit native `using MTL0 backend` logs and successful processing establish that this native Metal path works on the current Apple M1/macOS environment despite the separately observed PyTorch MPS failure. RSS is macOS `time -l` process memory and does not isolate GPU allocation. Metadata-only evidence, exact executable/library/model hashes, log digests and wrapper integration identity are in `results/infrastructure/whisper-cpp-small-metal-probe.json` and `whisper-cpp-medium-metal-probe.json`. Raw text and logs remain local. Both processes exited and released their compute allocation.

Batch file-independence provenance: pinned `src/whisper.cpp` initializes `whisper_full_params.no_context = true` at line 6107 and clears prior prompt state inside `whisper_full` at line 7095. The pinned CLI does not override this field. Native batch reports now state `decode.no_context: true` and identify that source provenance explicitly; the two completed infrastructure probes contained only one file each.

## Unquantized large-v3 staging

The strongest full-size Whisper candidate is staged separately as `ggml-large-v3.bin`, from the same pinned maintainer conversion revision `5359861c739e955e79d9a303bcbc70fb988958b1`. It must match SHA256 `64d182b440b98d5203c4f9bd541544d84c605196c4f7b845dfa11fb23594d1e2`. The pinned conversion card declares MIT; the official runtime's model-download script points to that maintainer repository. Acquisition evidence belongs in `results/infrastructure/whisper-cpp-large-v3-staged.json`; model bytes remain outside Git.

Staging means download and full-byte checksum validation only. It establishes neither successful model loading within 16 GB nor Metal throughput nor Portuguese ASR/direct-translation quality. A later allocated infrastructure probe and development-only comparison are required before selecting this candidate. The non-turbo large-v3 model supports direct speech translation; that task remains unmeasured until an actual run against verified human English references.
