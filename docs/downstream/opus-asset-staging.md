# Pinned OPUS assets staged without inference

All 11 files of `Helsinki-NLP/opus-mt-ROMANCE-en` revision `e9ca9975e3972afd80732f08ce01d3a1339f47f8` are now present in the immutable Hugging Face revision cache. The acquisition used `token=False` on metadata, card and snapshot requests. No authenticated service, model/tokenizer construction, generation, package installation or environment mutation was used.

The complete snapshot is 1,206,052,090 bytes, including PyTorch, TensorFlow and Rust alternate-format weights, source/target SentencePiece files, vocabulary, tokenizer/configuration, generation configuration and card metadata. Full download plus streaming hash verification took 47.31 seconds. The selected Python runtime's `pytorch_model.bin` is 312,087,009 bytes and matches publisher LFS SHA256 `9d77bbbd43a214959e027ffc8713fbe31f8609d14827fba645f1361ca20a6f3a`. Every LFS asset matches its publisher SHA256; every regular asset also matches its immutable Git blob SHA1. Actual SHA256 values for every file are recorded in `results/infrastructure/opus-assets-staged.json`.

The [exact checkpoint card](https://huggingface.co/Helsinki-NLP/opus-mt-ROMANCE-en/blob/e9ca9975e3972afd80732f08ce01d3a1339f47f8/README.md) declares Apache-2.0. The snapshot has no separate LICENSE file; this audit records the publisher card declaration, not a separate legal finding. Its card lists Portuguese/Brazilian/European Portuguese source-language codes and English as target, with normalization/SentencePiece preprocessing. That motivates the planned Portuguese→English candidate but supplies no new Portuguese or dialect-specific accuracy measurement. The published French benchmark is not evidence of our Portuguese performance.

Reproducer preparation was committed before any asset request (`6e4e877`), and the card/file plan was committed before weight download (`731b536`). The script itself verifies its bytes and plan against repository HEAD before staging:

```sh
.venv/bin/python scripts/stage_opus_assets.py audit results/infrastructure/NEW_OPUS_PLAN.json
# Review and commit the fresh plan before the next command.
.venv/bin/python scripts/stage_opus_assets.py download results/infrastructure/NEW_OPUS_PLAN.json .artifacts/model-staging/NEW_OPUS_STAGING.json
```

New report filenames preserve old evidence. The content-addressed Hub cache can be reused; model bytes remain outside Git. Future ASR→OPUS quality jobs still require compute allocation, the pinned decoder/runtime and verified human-reference development scoring. No neural model/tokenizer load, English output or quality metric was produced by this staging task.
