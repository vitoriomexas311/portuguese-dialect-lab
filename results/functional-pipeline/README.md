# Continuous 65-second pipeline check

The frozen [NATIONAL BR/PT pipeline](../pipelines/national.v1/policy.json) completed a real end-to-end functional check: detector routing, Portuguese ASR and OPUS English translation. The [verification record](national-65s.v1.json) has status `verified_functional_only`; no dialect, Portuguese transcript or English reference was available, so **accuracy was not evaluated**.

The [fixture provenance](../data/functional-librivox-sequential.json) records one continuous LibriVox *Os Lusíadas* excerpt, narrated by zaaf. The 120–185-second source window was fixed before model output, decoded sequentially and sliced to 65 seconds; it was not assembled from separate excerpts. Its recording attribution, public-domain statements and source/audio hashes are retained in that record. Audio and generated text remain private.

| Functional observation | Recorded result |
|---|---|
| Complete audio coverage | Three consecutive chunks: 0–30, 30–60 and 60–65 seconds |
| Actual ASR execution | Three native calls with verified Metal evidence hashes |
| Portuguese and English outputs | No empty chunks in either language |
| English mechanism | Frozen `Helsinki-NLP/opus-mt-ROMANCE-en` |
| Policy changes from this check | None |
| Process completion | Exit 0; cleanup verified no surviving owned processes |

The inner inference clock recorded **26.316 seconds**. The [outer allocated-stage guard](../infrastructure/allocated-stages/national-65s-composite-v1-f2e972888032.json) recorded **53.990 seconds** for the supervised composite command, including verification, process startup and other wrapper work. These clocks have different scopes; their difference does not isolate verification cost. This single functional observation is not a throughput benchmark.

Chunk timestamps describe coverage boundaries, not validated word alignment. Nonempty output does not establish correctness, supported dialect coverage or useful routing. The NATIONAL route's adverse held-out ASR result remains documented in the [ASR comparison](../asr-final/README.md); this check does not revise that finding or select a new policy.

See the [checked export, verification and inference instructions](../../docs/downstream/composite-pipeline.md). The functional record was committed as `2ba9e73` and its resource guard as `ab98de4`. The functional record binds the exact exported policy, fixture provenance, resource guard and retained private evidence by SHA256.
