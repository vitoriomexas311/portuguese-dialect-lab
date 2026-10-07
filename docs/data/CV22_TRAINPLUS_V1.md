# Versioned fine training append constructed; quality remains unmeasured

The integrated guarded builder created the private file `.artifacts/data/benchmark-regional-cv22-trainplus-v1.jsonl` under source `562f677f61774e12e17b58e55fbf4bcc5644f29d`. It contains **683 rows:442 train,142 development,99 test**, with **50/13/13 publisher account groups**. No model, waveform decoder, ASR hypothesis or quality score ran. The original benchmark file remains unchanged.

The first **903,547 bytes** are exactly the original657-record JSONL file, including order, formatting, fields and split assignments. Its before/after SHA-256 is `61b661a57b4c936e0a162859b0f3c29cf9114cf45ea27442e39b12aa8afd00d8`. The new manifest SHA-256 is `d295248c3e466656111b41488e2b22c9b7454ddfa705d1fc30926583a973c6be`. The appended26 original-labeled records belong to14 admitted B accounts, all TRAIN. The builder refreshed2,869 distinct original/protected audio-file hashes, including cryptographic reads of held-out bytes for isolation; **no held-out waveform/content/quality was decoded or evaluated**.

The task identity is separately versioned:

| Dataset | Benchmark identity |
|---|---|
| Original fine657 | `70f80f1e17e5e25b31f23c13de17b8663cb1e7d1b0c30e112730767e551f9a57` |
| TRAIN-only append683 | `67f213ded215e51d67bad7edde224e5e67f06086f977757c139aa510ad8bd616` |

The raw-manifest development/test ordered-ID digests match the original exactly. Later runner comparisons must also verify their seed-42 balanced-row evaluation digest, which has a different ordering convention. The old99 test rows are shared between views, not new independent evidence. No primary label was promoted; every original dev/test category still has only two or three account groups. Rights, self-report provenance and sparse2.39-minute additional-audio limitations remain in the [growth audit](CV22_TRAIN_GROWTH.md).

A later explicitly allocated comparison must use the committed original frozen shortlist once all planned screening is complete, full labels1.0 on both original416 and augmented442 training rows, and identical full142 development IDs. Keep C/checkpoints/pins unchanged. Do not rerandomize an .8 mask after adding accounts. Preserve the original primary .8 and original-budget deployment freezes; any beneficial augmented deployment choice requires its own pre-test selection identity/freeze. This preparation itself demonstrates no accuracy gain.

[Aggregate construction evidence](../../results/data/cv22-trainplus-v1.json), [committed protocol](CV22_TRAIN_AUGMENTATION_PROTOCOL.md), [builder](../../src/ptdialect/training_augmentation.py), [original exclusions](../../results/data/cv22-fine-training-growth.json). Raw manifests, account/clip lists, transcripts and audio remain private.
