# Selecting a measured experimental runtime

This integration prepares the end-to-end command to use Qwen ASR or instruction
MT **if** human-reference development results select them later. It supplies no
quality result or selection. Native baselines and their frozen queues are
unchanged. No speech model runs while preparing these adapters.

`selected_runtime.py` dispatches a `mlx-qwen3-asr` candidate to the existing
isolated generic Portuguese decoder. The checkpoint revision remains a
40-character Hugging Face Git commit. Wheel/source-tree, implementation, runtime
and adapter identities use explicitly named SHA256 fields of64 characters;
they cannot masquerade as Git commits. Exact actual runtime metadata is checked
again before decoding and returned output must prove a fresh complete guarded
worker with positive Metal allocation. Prompts, translation, CPU fallback,
unverified cache reuse and audio longer than30seconds are rejected. End-to-end
audio uses consecutive30-second chunks; this adapter loads its model separately
per chunk, so its runtime differs from the persistent-model study batch.

An English `mlx_text_mt` policy uses the already pinned instruction-MT adapter.
Its contract binds the complete checkpoint-file digest, environment, fixed
system prompt, decoder and wrapper sources. Observed load/validation seconds
are excluded from identity. Portuguese chunk texts go to fixed serial batches
of at most50 items, preserving order and all empty/capped outputs. Each batch
loads the model once; the report records all batch metadata and aggregate time
without inventing individual chunk timings. ASR exits
before the text worker begins, and missing/drifting identity fails the pipeline.

The existing frozen-policy loader still requires completed development
evidence with verified human English references and actual translation metrics.
The experimental speech backend has no Portuguese dialect-prompt mechanism;
unknown/abstained detection falls back to the selected generic ASR. Routing to a
different generic model is permitted only under separately validated routing
evidence. A frozen policy is created after development comparison and before
any sealed English test, never from a staged model or synthetic control.
