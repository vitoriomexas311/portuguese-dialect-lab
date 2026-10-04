# Five-region development confound diagnostics

Measured on 2026-12-01 from integrated commit `b86e5fd00754028e2be39904113934671f27c780`; its controls module is identical to approved `f3f1e5d`. [Recorded results](confound-controls-s42-20261201T190419071060+0000.json) and [cohort matching evidence](cohort-match.json) retain portable benchmark identity `70f80f1e17e5…`, configuration, provenance and digests. No neural model ran and no sealed-test audio or quality result was accessed.

This is the frozen Common Voice 17 **exploratory** benchmark: interior São Paulo, Mineiro, Nordestino, Carioca and Paulistano exact reviewed self-reports. These are unequal geographic scales, not five uniformly adjudicated city dialects. Up to 150 train and 50 dev clips **per label** were sampled with seed 42; the same 0.8 contributor-group mask retained 327 training clips from 29 accounts and excluded an 89-clip/eight-account pool. Development contains 142 clips from 13 accounts. All 24 completed detector runs with this benchmark identity had identical train/dev digests at audit time.

| Category | Labeled training clips/accounts | Excluded pool clips/accounts | Development clips/accounts |
|---|---:|---:|---:|
| Interior São Paulo | 65 / 5 | 14 / 1 | 21 / 2 |
| Minas Gerais | 64 / 6 | 10 / 1 | 41 / 3 |
| Northeast aggregate | 84 / 7 | 21 / 2 | 16 / 3 |
| Rio de Janeiro city | 72 / 8 | 40 / 2 | 40 / 3 |
| São Paulo city | 42 / 3 | 4 / 1 | 24 / 2 |

| Diagnostic | Speaker-weighted macro-F1 | Accuracy | Balanced accuracy |
|---|---:|---:|---:|
| Training-prior majority | 0.075 | 0.231 | 0.200 |
| Constant probabilistic prior | 0.075 | 0.231 | 0.200 |
| Stratified random, seed 42 | 0.216 | 0.250 | 0.225 |
| Header nuisance | 0.229 | 0.307 | 0.311 |
| Headers plus lightweight signal summaries | 0.272 | 0.291 | 0.297 |
| **ORACLE ground-truth reference text** | **0.313** | **0.325** | **0.325** |

All metrics use the shared contributor-weighted implementation. The random prediction control's macro-F1 mean over twenty RNG seeds is 0.208, standard deviation 0.057. This is variation over predictions on one fixed cohort, **not** uncertainty over newly sampled speakers. The speaker-weighted training prior selects Carioca as the majority class; a constant prediction explains its low macro-F1 despite 0.231 accuracy.

Each nuisance model used exactly 327 train and 142 dev clips. Header input comprises five fields: capped duration, sample rate, channel count, subtype and format. The larger control adds five signal summaries computed from at most the first ten seconds. No identity, filename, source, geographic string or reference transcript entered either nuisance classifier. Energy and zero-crossing measurements contain speech properties as well as recording effects: this result cannot identify a particular shortcut. The larger nuisance model improves macro-F1 while its balanced accuracy falls, so it does not dominate the header model across metrics.

All 327 training and 142 dev references were available; they contain 325 and 141 unique normalized prompts. Exactly **one dev clip (0.704%)** shares a training prompt after NFKC/case/whitespace normalization. Rare exact overlap does not rule out shared character sequences, prompt selection, orthography, topics or style. This is read speech: supplied text predictability is not proof of a regional pronunciation distinction. The oracle classifier consumes **ground-truth transcripts unavailable to an audio-only deployment** and must never be promoted as a deployable detector or counted as another tested detector method.

For descriptive context, the strongest existing matched dev detector at this audit was D27 at macro-F1 0.515, above the oracle-text 0.313 and nuisance 0.272 point estimates. These comparisons have no paired significance/uncertainty calculation and do not prove D27 uses only accent cues. The small two/three-account dev groups leave substantial generalization uncertainty; this diagnostic does not establish thirty-label, worldwide or spontaneous-speech coverage.

The complete diagnostic took 1.56 seconds excluding Python startup, with BLAS/OpenMP limited to one thread. This is not a neural detector's inference latency. Existing national control result bytes, label order, manifest/train/dev digests and its 236-train/79-dev cohort were verified unchanged without reopening national audio. These six diagnostics add **zero** deployable detector configurations to the campaign count. Definitions and reproduction command are in [confound-controls.md](../../docs/methods/confound-controls.md).
