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

The implementation fingerprints all frozen parameter bytes before and after adaptation. Local `.artifacts/models/*.pt` saves only trainable adapter/head tensors, immutable base pin, labels, configuration and source hash. No base checkpoint is copied into that artifact or Git, and no pretrained weights or audio belong in commits. Reloading requires the identical base revision and matching wrapper code.

Only completed train runs emit ordinary D35 development metrics and a selected epoch. Smoke records use a separate throughput-smoke phase and cannot count as detector completion. The generic cached-feature estimator factory explicitly blocks D35 and directs callers to this specialized workflow; it never substitutes D11's linear probe.

The final uncached CPU development evaluation records wall time covering audio read/resampling, processor, adapted encoder, pooling and head, plus development-loss bookkeeping; model loading is excluded. This is an actual measured pipeline rate, not the frozen feature cache's latency. Reporting must label its scope and must not assume frozen Whisper costs are identical after adaptation.

Three tiny mocked-encoder controls passed without loading/downloads: last-two q/v targeting with actual adapter/head updates and unchanged base fingerprint; training/development speaker-overlap rejection; and explicit generic-factory blocking. They validate isolation and gradient controls only. Performance, memory and throughput remain unmeasured until separately allocated real runs produce evidence.
