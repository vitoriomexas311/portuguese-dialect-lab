# D36 national cached-head comparison protocol

The coordinator allocated one national screening refit after current-source D38 extraction filled the required CPU caches. An earlier D36 cache-only guard failure remains a failed attempt; it is not overwritten or converted into a result.

The fixed method is D36's existing equal-label/equal-speaker weighted scaler and logistic objective over the unchanged XLS-R/WavLM/Whisper three-head equal probability vote. Recipe: national `benchmark.jsonl`, seed42, 80% labeled training groups,150/50 per-label caps, up-to10s, dev only, no C/weight search. This is one existing method/configuration measured on another matched task, not a new method count.

Committed `scripts/d36_national_cache_only.py` patches `features._FrozenEncoder`, `features._audio` and `mlx_features._execute` to raise before any speech-model construction, waveform read or MLX worker execution. Cache misses fail without fallback. A successful run must report an empty forbidden-call counter. The external committed supervisor imposes120s and10GiB descendant RSS; classifier fitting has a60s cap. Only the three CPU linear heads train on labeled training rows.

From main with its environment, after this recipe/guard source commit exists and only under the explicit allocation:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python \
  /absolute/path/to/committed/worktree/scripts/d36_national_cache_only.py \
  --evidence results/infrastructure/d36-national-cache-only-attempt-2.json
```

`PYTHONPATH=src` selects integrated model code from main, while the saved script/commit hash identifies the committed operational guard. The evidence file refuses overwrite and retains command, model-code commit, guard-source commit/hash, parent resource result, exact output run path and forbidden-call proof. Standard timestamped method JSON preserves actual metrics or failure. No sealed-test audio or predictions are accessed. A subsequent active-learning extension is separately declared and does not run under this allocation.

The second attempt timed out after120s while the large Medium extraction held the shared `.model.lock`; its running record and watchdog failure are retained, with no completed proof or score inferred. The coordinator then authorized a scoped no-op `_model_lock` **only while all three extraction-denial guards are installed**. Cached tensors are immutable/atomically written and this worker cannot create any new vector: a miss still reaches a denied constructor or audio path and fails. The frozen extractor/router files and cache identities remain unchanged. Success reports the read-only lock-bypass count separately from the forbidden-call count. Two synthetic controls verify denial/restoration and prevent treating a denied call as a successful cache-only run.
