# D35: optional end-to-end detection adaptation

D35 was declared after validation research, not within the original thirty configurations. It addresses a specific hypothesis: a frozen ASR encoder may suppress useful fine regional pronunciation information, and small supervised low-rank updates might recover it. A national-variety result cannot establish regional success. This candidate is optional and throughput-gated; no pretrained-model execution, adapter-quality measurement or successful fine-tuning is implied by implementing it.

The [LoRA paper](https://arxiv.org/abs/2106.09685) motivates low-rank trainable updates. This custom Whisper encoder detector does not reproduce the paper's original language-model experiments. It adds no decoder adaptation, vocabulary changes, dialect token or translation training.

## Exact adaptation

Use cached `openai/whisper-small` at revision `973afd24965f72e36ca33b3055d56a652f456b4d`, CPU only. Freeze every base parameter and keep the encoder in evaluation mode. Wrap q_proj and v_proj in its last two layers with `base(x) + (alpha/rank) * B(A(dropout(x)))`. Rank=8, alpha=16, adapter dropout=0.1; A uses Kaiming initialization and B starts at zero. Only adapter dropout and the class head enter training mode.

Mean and population standard deviation over the valid audio prefix produce 1,536 values. Audio preprocessing matches the existing mono/16-kHz/first-ten-seconds extractor; the processor pads for Whisper's thirty-second input, while pooling retains `ceil(actual_seconds * 50)` encoder frames. No reference Portuguese text, translation, source ID or speaker ID enters the network.

AdamW uses 3e-4 for adapters, 1e-3 for the class linear head and weight decay 0.01. Batch size is one, with eight-example gradient accumulation; a partial final accumulation group uses its actual size. Class-weighted cross entropy uses sum reduction so weighting does not cancel within a singleton batch. At most three epochs are trained. Select the lowest speaker-weighted development loss and stop after an epoch fails to improve. Reusing development examples for epoch selection and reported validation metrics creates selection optimism and must remain explicit.

## Data and resource gates

Use the frozen manifest's training/development rows, balanced sampling at up to 150 training and fifty development clips per supported label, followed by the current speaker-based labeled fraction 0.8 and run seed. Primary development support requires five contributor groups per label; `--allow-exploratory` permits two for exploratory regional work. Training/development speaker or session overlap blocks preparation. Test records are considered only for structural split-isolation validation; test audio, targets and losses never enter training or epoch selection. Corpus self-reports remain their actual annotation provenance.

The coordinator must allocate every pretrained run. First run `--mode smoke`, which performs two optimizer steps comprising sixteen microbatches. The prototype checks a five-minute deadline and a 10-GiB peak process-RSS ceiling. Python SIGALRM and per-microbatch checks cannot interrupt every native operation at an exact instant; launch under an external process watchdog of 300 seconds for a strict hard cap. Kill/timeout or memory failure cannot be reported as a passed smoke.

The smoke extrapolates its measured training rate to three epochs, adding a conservative development-forward allowance. A train job requires a saved `gate_passed` record matching training/development digests, base revision, source hash and configuration, with estimated completion ≤2,700 seconds and memory below the ceiling. Launch train under a 2,700-second external watchdog as well. The estimate is a gate, not a guarantee: actual epochs may time out or exhaust memory. No MPS execution or fallback model is authorized by this prototype.

```sh
python -m ptdialect.lora_study --mode smoke --manifest .artifacts/data/benchmark.jsonl --seed 42
python -m ptdialect.lora_study --mode train --manifest .artifacts/data/benchmark.jsonl \
  --seed 42 --smoke-record results/experiments/D35/<matching-smoke>.json
```

For the separately frozen regional manifest, add `--allow-exploratory` to both commands and use the same manifest/seed. Do not invoke these commands while another substantial model job owns the compute allocation.

## Artifacts and evidence

The implementation fingerprints all frozen parameter bytes before and after adaptation. Local `.artifacts/models/*.pt` saves only trainable adapter/head tensors, immutable base pin, labels, configuration, source hash, training code commit, training-ID digest, ten-second duration and a deterministic tensor-state checksum. No base checkpoint is copied into that artifact or Git, and no pretrained weights or audio belong in commits. A source-file change during training aborts artifact creation rather than mislabeling it with later code.

`load_trained_adapter(local_pt_path)` returns `(model, processor, labels)`. Loading uses `torch.load(weights_only=True, map_location="cpu")` and rejects a missing/nonlocal file, unexpected schema, wrong base pin, mismatched configuration/duration/source, invalid label order, absent provenance, unknown tensor names, wrong shapes, nonfinite/non-float32 state or a checksum mismatch. Actual model parameter keys are checked again against the reconstructed last-two-layer wrappers. The base loader is cached-only and fixed to the reviewed checkpoint; payload metadata cannot redirect it to remote weights. The strict source check intentionally requires the training wrapper version; later compatibility changes need an explicit review/versioned migration, not a silent bypass.

`predict_audio_artifact(local_pt_path, records)` returns `(probabilities, runtime_identity)` without any ground-truth label. It copies only each record's ID/path, selects evaluation behavior explicitly, and executes under `torch.inference_mode()`. Runtime identity includes label order, checkpoint/config/source identity, training provenance, tensor and artifact checksums, processed audio duration, load time and measured uncached audio-to-probability time. It then disposes the model/processor. The pipeline timing includes audio decoding/resampling/processor/encoder/pooling/head and excludes model loading. Calling the lower-level loader leaves model lifetime with its caller.

Only completed train runs emit ordinary D35 development metrics and a selected epoch. Smoke records use a separate throughput-smoke phase and cannot count as detector completion. The generic cached-feature estimator factory explicitly blocks D35 and directs callers to this specialized workflow; it never substitutes D11's linear probe.

The final uncached CPU development evaluation records wall time covering audio read/resampling, processor, adapted encoder, pooling and head, plus development-loss bookkeeping; model loading is excluded. This is an actual measured pipeline rate, not the frozen feature cache's latency. Reporting must label its scope and must not assume frozen Whisper costs are identical after adaptation.

## Durable long-trial checkpoints

Training writes private recovery state to `.artifacts/lora-checkpoints/<run_id>/latest-step.pt` every ten completed optimizer updates. After each complete epoch and its actual development-loss evaluation, it also writes `epoch-NN.pt`. Files are written to a temporary sibling, flushed/fsynced, then atomically replaced. An interrupted replacement cannot turn a partial file into the last valid checkpoint.

Each checkpoint contains the current adapter/head payload, adapter/head-only optimizer state, CPU Torch RNG state, completed-epoch/update/microbatch counts, measured development-loss history and the best adapter/head tensor state observed so far. Base checkpoint pin, configuration, source hash, training-ID digest and training commit are preserved through the nested artifact payload. Optimizer parameter membership is checked to exclude frozen backbone parameters; no pretrained weights are duplicated. A source change aborts checkpoint creation rather than falsely attributing later code to earlier updates.

After durable writes, the public experiment JSON remains `status="running"` and records progress counts, latest checkpoint path and actual training loss. Development-loss history appears only after evaluation actually finishes. No successful detector metrics are fabricated for an incomplete epoch or throughput smoke. A watchdog/crash may leave the final public record marked running; the supervising coordinator must record termination status, while the last complete private checkpoint/history survives.

This is recovery evidence, not an implemented automatic resume pipeline. Partial accumulated gradients are not saved; checkpointing occurs at completed optimizer updates. Private checkpoint tensors/optimizer/RNG files remain outside Git. A timed-out job must not be labeled completed merely because an earlier epoch or best adapter state survived.

Six tiny mocked-encoder controls passed without loading/downloads: last-two q/v targeting with actual adapter/head updates and unchanged base fingerprint; training/development speaker-overlap rejection; explicit generic-factory blocking; exact probability reproduction after adapter-only round-trip plus label-free inference/model disposal; rejection of missing keys, wrong shapes, checksum, pin and config before base loading; and an atomic private-checkpoint round trip preserving best state/history/optimizer metadata without temporary-file residue. They validate isolation, serialization and gradient controls only. Performance, memory and throughput remain unmeasured until separately allocated real runs produce evidence.
