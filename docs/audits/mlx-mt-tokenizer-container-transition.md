# MLX MT tokenizer-container incident and prospective v3

This audit uses committed public records at source snapshot `61b3c13`. It does not inspect live/private outputs or claim English benchmark success. The [failed conditional DEV v2 report](../../results/conditional-english/mlx-dev.v2.json), preserved in `7e1b6a3`, has `status: failed`, `quality_evaluated: false` and zero sealed-test rows accessed. The batch failed before model loading and completed no translations. Its [separate process guard](../../results/infrastructure/allocated-stages/english-mlx-dev-v2-33ad07c68bc3.json), committed in `7bc6099`, records exit code 2 and verified cleanup with no surviving owned processes. This is an interface failure, not measured translation quality.

## Actual diagnosis and narrow repair

The [isolated-tokenizer diagnosis](../../results/infrastructure/mlx-mt-tokenizer-container-diagnosis.json) reproduced the issue without a model or corpus references. The unchanged Transformers 5.25.0 environment defaults to a `BatchEncoding` container, while the worker strictly expects one flat integer list. Explicit `return_dict=False` returned a list with **the same input token IDs** on the twenty-two-token synthetic diagnostic.

Commit `2dcd300` adds that one keyword to the worker call and changes the wrapper's default experiment path to the prospective v2 experiment. Commit `cc3cccb` freezes [that versioned experiment](../../configs/qwen3-mt-experiment.v2.json). The worker SHA becomes `d004d6a07b7250cb6202f8e48b0e191a6bf8baff1b8e213c28f25cd52d9bddd0`; the new runtime identity retains this change instead of pretending to reuse the old source identity.

The [actual fixed-tokenizer preflight](../../results/infrastructure/mlx-mt-tokenizer-flat-list-preflight.v3.json), committed in `d2bd631`, separately verified the complete translation prompt: seventy-nine input token IDs exactly match the original default container's `input_ids`; empty source is skipped, and the length guard is unchanged. No model, audio or reference was opened. The two fixtures differ, so their twenty-two/seventy-nine token counts are not a before/after tokenization change.

## Bounded execution evidence, without accuracy labels

The [allocated two-string generation smoke](../../results/infrastructure/mlx-mt-flat-token-generation-smoke.v2.json), committed in `e464b02`, completed both synthetic inputs in 9.745 seconds. Actual MLX Metal execution was verified; both outputs stopped naturally, with zero generated-empty outputs and zero token-cap hits. It opened no corpus or reference and explicitly sets `quality_evaluated: false`. The [supervisory record](../../results/infrastructure/allocated-stages/mt-flat-token-smoke-v2-d1b58c82e56c.json), committed in `381915f`, records exit zero and clean process termination. Its 9.829-second wall time has a different measurement scope from the child smoke timer; it is not another model-quality experiment.

Twenty model-free controls also pass: thirteen [MLX worker/adapter controls](../../tests/test_mlx_mt.py), five [English batch controls](../../tests/test_english_batch_runtime.py) and two [offline identity controls](../../tests/test_offline_model_identity.py). They cover strict pins/input boundaries, empty and partial batches, token limits, fresh per-item state, serial batching and cleanup; mocked controls do not measure translation accuracy.

## Prospective v3 identity and unchanged comparison

The [v3 transition](../../results/conditional-english/tokenizer-container-transition.v3.json), committed in `61b3c13`, passes all six strict parity checks. [Comparison v3](../../results/conditional-english/comparison.v3.json) preserves the same three mechanism families, model revisions/weights, installed packages, prompts, decoding, custody, metrics and NATIONAL ASR policy. The corrected MLX recipe has the new ID `ea8103b1d41e1567d169264b5d47d015a618e5fb7084dd4664fed5a4676f02db`; it is not a new foundation family or an additional independent method. Runtime/source pins are genuinely new even though the token content and scientific recipe are unchanged.

Historical OPUS v2 and failed MLX v2 remain preserved. Cross-comparison ASR reuse was not relaxed, and no quality gate was weakened. Fresh prospective v3 OPUS/MLX/direct runs require actual complete DEV evidence and frozen selection before any authorized test100 evaluation. The repair, synthetic smoke and passing controls supply no English benchmark score. Final-ledger generation remains deferred until coordinator authorization.
