# Pinned Whisper-medium staging and resource pilot

The public checkpoint `openai/whisper-medium` at revision `abdf7c39ab9d0397620ccaea8974cc764cd0953e` was downloaded and hashed without importing Torch/Transformers, loading a model or reading audio. [Actual staging evidence](../../results/infrastructure/whisper-medium-staging.json) records all five asset hashes and architecture/processor fields. The 3,055,544,304-byte `model.safetensors` SHA-256 is `62f73550fa6db24b0c6f6c5962bd0dae80fa644e93cde9cd9c3792971b47fd28`, matching the Hub's advertised LFS checksum. The file remains in the ignored shared Hugging Face cache; no weights enter Git. Metadata files are hashed locally against their immutable revision paths and reported sizes; no independent LFS SHA exists for those small files.

The pinned [HF card](https://huggingface.co/openai/whisper-medium/blob/abdf7c39ab9d0397620ccaea8974cc764cd0953e/README.md) declares `apache-2.0`. The separately pinned [upstream LICENSE](https://raw.githubusercontent.com/openai/whisper/86098128c0b4f24f0e2aa2994de830614b474227/LICENSE) is MIT. These are preserved as separate provenance declarations, not silently unified or adjudicated. The architecture has 24 encoder and 24 decoder layers, width1,024; the processor uses80 Mel channels,16kHz, hop160, n_fft400,30s padding. D11 mean/std width is2,048. The full cached safetensors include decoder weights even though the detector executes only the encoder.

## Prepared pilot; run only after coordinator releases compute

From the integrated main repository and its environment:

```sh
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python \
  -m ptdialect.checkpoint_probe \
  --manifest .artifacts/data/benchmark-regional.jsonl \
  --output results/infrastructure/whisper-medium-probe.json \
  --cache .artifacts/features --timeout 300 --memory-gib 10
```

The watchdog starts an offline CPU subprocess, verifies all staged files exist locally and forces the explicit checkpoint pin. It chooses the two longest duration-capped **training** clips (stable-ID tie break), records their sanitized feature identities/cache keys, and refuses a cached pilot rather than mistaking cache access for inference. It reads no development/test audio and computes no quality score. Standard `.artifacts/features` keys let the subsequent matched run reuse these two genuine rows; a deliberate rerun must preserve prior evidence and use a fresh pilot cache namespace.

Wall time includes startup, model loading and inference. The parent samples worker RSS via OS `ps` every0.25s and kills its process group above10GiB or after300s. This is a sampled stop guard, not an OS address-space reservation: transient peaks between samples and descendants are not measured. The worker creates no extra model processes. Failure preserves partial JSON/logs with explicit status. A passed pilot records load/inference/audio timing plus projected558-or-actual train/dev-row cost; actual cohort count is derived from the supplied manifest.

Whisper's padding makes per-row compute relatively insensitive to input length. Therefore row-count extrapolation is the primary rough allocation estimate; audio-duration extrapolation is also retained but can understate work for shorter read clips. Two samples cannot establish a latency distribution or satisfy the separate >=100-row cost-table requirement. Full extraction still requires coordinator allocation and a remaining-time budget. No medium score or successful resource gate is asserted by staging alone; large-v3 is not staged.
