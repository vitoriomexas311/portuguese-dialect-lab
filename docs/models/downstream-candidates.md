# Speech and translation candidate evidence

Primary sources checked during planning; actual run manifests must pin checkpoint revisions and retain the governing license for each artifact. A permissive license does not establish representativeness or dialect accuracy. Package code and model weight licenses can differ.

| Candidate | Role / source-backed limitation |
|---|---|
| [Whisper](https://github.com/openai/whisper) | Repository releases code/weights MIT. Generic Portuguese ASR baseline and non-turbo direct speech-to-English comparator. [HF large-v3](https://huggingface.co/openai/whisper-large-v3) labels its distribution Apache-2.0, so record the artifact actually used. |
| [Whisper turbo](https://github.com/openai/whisper/blob/main/README.md) | ASR comparator only: official README says not trained for translation. |
| [Parakeet TDT v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | 600M, CC BY 4.0. Official card says its Portuguese training uses European Portuguese while many benchmarks use Brazilian Portuguese; this motivates testing regional routing, without predicting a win. |
| [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) | 0.6B/1.7B, Apache-2.0, Portuguese supported. Advertised Chinese dialect support must not be presented as Portuguese dialect identification. Optional candidate, not implemented as a silent fallback. |
| [Canary 1B v2](https://huggingface.co/nvidia/canary-1b-v2) | CC BY 4.0, Portuguese ASR and Portuguese speech→English text. Optional runtime feasibility gate; no claim of local benchmark completion. |
| [OPUS-MT ROMANCE→English](https://huggingface.co/Helsinki-NLP/opus-mt-ROMANCE-en) | Apache-2.0 card, lists Portuguese including Brazilian/European variants. Lightweight text-translation baseline. |
| [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | Apache-2.0 optional quantized text translation/glossary comparator, quality unmeasured until run. |
| [SeamlessM4T v2](https://huggingface.co/facebook/seamless-m4t-v2-large) | CC BY-NC 4.0; keep research-only comparison separate from permissive recommendation. |
| [NLLB distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M) | CC BY-NC 4.0; card states research rather than production deployment. |

Apple Silicon runtimes: [whisper.cpp](https://github.com/ggml-org/whisper.cpp) documents Metal/Core ML and quantization; [Apple MLX Whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) provides another local option. This repository initially uses Transformers for inspectable adapters, and records their measured performance rather than borrowing a different runtime's claims.

Current [CTranslate2 hardware docs](https://github.com/OpenNMT/CTranslate2/blob/master/docs/hardware_support.md) list experimental Apple MPS support with explicit device selection; do not repeat the older blanket claim that Apple GPU support is absent. Pin and smoke-test any selected version.

Fine-tuning is conditional on data and measured resources. [Qwen3-ASR's official recipe](https://github.com/QwenLM/Qwen3-ASR/blob/main/finetuning/README.md) documents GPU training and FlashAttention recommendations; full 30-dialect fine-tuning is not promised for a 16 GB local twelve-hour study. No paid compute is authorized by this repository.
