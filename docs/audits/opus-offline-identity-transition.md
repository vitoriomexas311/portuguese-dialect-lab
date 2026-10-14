# OPUS offline identity failure and prospective v2

This audit records the failed conditional-English DEV attempt and its prospective loader repair. It does not report English quality, a selected English winner or completed test100 evaluation. Only committed public metadata and source were inspected; live/private outputs were not opened.

## Preserved failure

The [v1 scientific report](../../results/conditional-english/opus-dev.v1.json), committed in `577cb88`, has `status: failed`, `quality_evaluated: false` and zero sealed-test rows accessed. It failed with `OfflineModeIsEnabled`: identity resolution called Hugging Face's metadata API despite already receiving the immutable OPUS revision `e9ca9975e3972afd80732f08ce01d3a1339f47f8`. Offline mode correctly denied that request. This is an identity-loader failure, not evidence of poor Portuguese→English translation.

The separate [allocated-process record](../../results/infrastructure/allocated-stages/english-opus-dev-v1-34e007074f9c.json), committed in `519104e`, preserves process exit code 2 and verified cleanup with no surviving owned processes. Its 166.84-second supervisory wall time is distinct from the child report's 147.42 seconds; they are observations of one attempt, not two quality experiments. Original v1 evidence remains unchanged.

## Narrow source repair and cache control

Commit `930fa37` changes `_model_identity` in `downstream.py`: a supplied forty-character lowercase hexadecimal commit is returned as the requested identity without calling `HfApi`. Mutable tags or unspecified revisions retain the existing resolver. This does not relax checkpoint/file verification or permit an implicit model download.

| Identity-loader source | SHA-256 |
|---|---|
| Preserved v1 `downstream.py` | `ed030a2384df7759a3a0b604825027c7db1935fac0d68c40926373f05c887237` |
| Prospective repaired source | `0a003264bfee3903f0727711d96bb7a8ade7e7758f894c7f1f431c3710c4f596` |

The [actual cache preflight](../../results/infrastructure/offline-opus-cache-preflight.v2.json), committed in `9d99962`, passed with the metadata resolver denied and `local_files_only: true`. It loaded the pinned `MarianTokenizer` from cache, with a 512-token maximum. It loaded no model, opened no audio/references and evaluated no quality. [Literal identity controls](../../tests/test_offline_model_identity.py) distinguish the immutable no-resolver path from the mutable-tag resolver path. These controls cannot establish successful MT inference.

## Prospective comparison, without changing the mechanisms

The [v2 transition record](../../results/conditional-english/offline-loader-transition.v2.json), committed in `ee0a409`, binds the failed report, both source hashes and [comparison v1](../../results/conditional-english/comparison.v1.json)/[comparison v2](../../results/conditional-english/comparison.v2.json). All seven recorded parity checks passed. The three English mechanisms, model revisions/weights, decoding, complete NATIONAL ASR policy/runtime snapshot, benchmark custody, fixed candidate rule and metric-package versions remain identical. Only loader identity/provenance, versioned paths and associated hashes change.

No backend, model weight or package was changed. In particular, the recommended `sacremoses` warning did not trigger an installation or a tokenizer substitution. V2 requires its own actual complete DEV evidence and frozen selection before any authorized test100 comparison. The failed attempt supplies no English quality, and this prospective repair is not an additional independent scientific method. The final completion ledger remains deferred until coordinator authorization.
