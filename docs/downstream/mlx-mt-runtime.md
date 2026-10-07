# Isolated batch MT implementation and development study

`MLXTranslationAdapter` is an experimental adapter, outside the frozen pipeline factory. No real tokenizer, neural model, translation or GPU operation was run to add it. Its constructor validates committed experiment/source/model metadata and staged file hashes without loading a neural model. `load_seconds` is **None** until the isolated batch worker runs; actual per-batch neural load time is in its metadata.

`configs/qwen3-mt-experiment.v1.json` freezes the executable implementation hashes, system prompt, input/output rules and staging metadata before quality inspection. It is the current execution recipe; `qwen3-mt-probe.v1.json` remains the earlier unexecuted staging outline. Model revisions are actual 40-character Hub Git commits. Installed wheel/source SHA256 hashes are typed as package/source identities, not Git revisions.

## Data boundary and lifecycle

`translate_batch(texts)` accepts a list of 1–50 machine ASR strings and returns `{"translations": [str, ...], "metadata": {...}}`. It rejects rich rows/dictionaries, references, labels and extra input-schema keys. The worker file contains only `asr_hypotheses`, while its separate run specification contains model/environment/prompt settings. This is an API boundary, not a claim that software can distinguish a caller mislabeling reference text as a machine string. The development study obtains strings only from matched committed ASR evidence.

Each source is JSON-quoted in a fresh user message. The fixed system message requires Portuguese→English translation preserving meaning, names and numbers; source instructions are data. No dialect hint or English reference enters generation. Every complete chat is tokenized and checked against 1024 input tokens **before the batch's neural model loads**. Oversized input is rejected explicitly, with no truncation or subset repair.

The isolated worker uses one persistent neural model within a batch. Every item gets fresh chat content and a newly created KV cache. Installed MLX-LM's tokenizer wrapper also copies/resets its streaming detokenizer per caller. Greedy argmax sampling and 256 maximum new tokens are explicit. `translate(text)` is a convenience call that starts a fresh one-item worker/model load each time; it is not a persistent interactive session. Batch all post-ASR segments when evaluating a pipeline, after ASR has exited. `close()` waits for a synchronous call and retains all evidence.

| Outcome | Treatment |
|---|---|
| Empty/whitespace ASR input | Deterministic empty English string; count empty source; do not ask an LLM to invent input. An all-empty batch loads no neural model. |
| Valid EOS with empty generated text | Preserve/count empty output and score it as the model hypothesis. No retry, reference repair or row removal. |
| 256-token length limit | Preserve bounded output and score it; set `reached_token_cap`, count it, and mark that not all outputs naturally stopped. It is not described as a natural EOS completion. |
| Unknown/missing/contradictory stop metadata | Structural failure; retain private evidence and return no quality-ready complete batch. |
| Pin, runtime, timeout, memory, missing-item or order failure | Infrastructure failure; no full-corpus translation score. |

A successful batch status means the declared bounded decoding produced a structurally complete list, including genuine empty and capped strings. It does not promise complete/correct English translations. Reliability constraints can later use cap/empty counts, while quality metrics must retain every valid bounded hypothesis.

## Pinning, isolation and resource scopes

The parent requires byte-identical committed model/environment evidence and experiment source hashes. The worker checks its own source hash and all staged model/tokenizer/config file digests, Python environment/version, all 40 distribution versions/METADATA/RECORD hashes, **every hashed installed file in those RECORDs**, and separately captured critical source/compiled-module hashes. These checks finish before importing a neural framework or loading weights. The worker uses its own pinned interpreter with `-I`, local files, remote-code trust disabled and HF/Transformers offline flags. It starts no service and calls no hosted inference endpoint. Core and mlx-asr environments remain unchanged.

Neural loading/evaluation and generation use an explicitly selected MLX GPU stream, with no CPU fallback. A completed real run must record device/stream information plus successful generation; availability alone is not accepted. Until such a run exists, Metal feasibility remains unmeasured.

The default probe budget is 300 seconds; any later batch wall-budget change is explicit and recorded. MLX's 10 GiB memory API is documented by its installed stub as an allocation **guideline**, not a hard OS/RSS cap. The parent independently samples its owned process group's RSS every 0.2 seconds and kills the complete group on an observed excess above 10 GiB, timeout or failed RSS monitoring. This sampled abort cannot guarantee zero transient overshoot between observations. macOS `time -l` also records worker peak RSS; that differs from sampled group RSS and isolated GPU allocation. No system wired-memory limit, global setting or service is changed.

Private run files remain under `.artifacts/mlx-mt/`: the ASR-only input, worker specification, raw strings/token counts/stop flags, checkpoints, stderr/stdout and parent/worker reports. Structural partial failures cannot masquerade as a full returned list. Raw translations are retained without stripping model explanations or repairing facts using references; whitespace at the string boundary is normalized while raw generation remains saved.

## Saved-ASR study after compute allocation

`ptdialect.mlx_mt_study` requires the committed native translation pilot plan, its exact custodian dev-only 50 file path/hash, 50 verified human English development rows, and committed generic Portuguese ASR evidence matching that same benchmark/reference/sampling identity. A full/sealed manifest path is rejected **before it is opened**. A source ASR evidence record outside this cohort is rejected before its private prediction file is opened. Private predictions must have exactly the approved IDs, aligned references/speakers/provenance and string hypotheses.

Only `[row["prediction"], ...]` crosses into the batch adapter. Human English references stay in the scoring process. Scoring waits for all 50 strings and matching worker expected/completed counts. All genuine empty and token-capped strings remain in chrF++/BLEU. A failed/partial job records no translation metric. No sealed 100 English reference is needed or opened.

After allocation and a successful bounded infrastructure probe, the study command is:

```sh
PYTHONPATH=src .venv/bin/python -m ptdialect.mlx_mt_study COMMITTED_ASR_EVIDENCE.json .artifacts/data/covost2/manifest.translation-dev.jsonl results/mt/FRESH_MLX_STUDY.json
```

This command actually loads/runs the isolated translator; adding this documentation does not execute it. Use the same saved ASR predictions for paired Qwen-versus-OPUS cascade comparisons. `ptdialect.downstream_comparison` can compute speaker-cluster paired intervals from their saved private `predictions.jsonl` files. The study has 50 distinct contributors, but selection is still development-adaptive; freeze the entire recipe before the sealed 100 final test. A winning development score is required before registering this adapter in the selected pipeline factory.

Seventeen model-free controls cover reference/source schema isolation, quote preservation, full-batch input-token gates, checksum/source pin failures before load, one model/fresh per-item KV behavior, fixed 256-token calls, retention of empty/capped outputs, deterministic empty-input handling, invalid stopping metadata, partial-count rejection, timeout group cleanup and RSS abort. Pure static constructor and isolated 40-distribution RECORD validation passed. No translation quality or GPU inference success is claimed.
