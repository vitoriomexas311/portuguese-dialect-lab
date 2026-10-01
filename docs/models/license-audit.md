# Pinned model-license audit

`results/infrastructure/model-license-audit.json` records exact model revisions, README hashes and primary model-card URLs. It is metadata evidence, not a legal opinion. Model weights and code have separate licenses; downloading a model does not authorize relicensing it.

| Weight artifact | Declared model-card license |
|---|---|
| facebook/wav2vec2-base | Apache-2.0 |
| facebook/wav2vec2-xls-r-300m | Apache-2.0 |
| facebook/hubert-base-ls960 | Apache-2.0 |
| openai/whisper-small via Hugging Face | Apache-2.0 in this artifact's card; original Whisper repository has MIT terms |
| speechbrain/spkrec-ecapa-voxceleb | Apache-2.0 |
| facebook/wav2vec2-lv-60-espeak-cv-ft | Apache-2.0 |
| microsoft/wavlm-base-plus | Card's License section links **CC-BY-SA-3.0**, not a permissive implementation-code license |

The [pinned WavLM card](https://huggingface.co/microsoft/wavlm-base-plus/blob/4c66d4806a428f2e922ccfa1a962776e232d487b/README.md) links to [Microsoft UniSpeech's license](https://github.com/microsoft/UniSpeech/blob/8f8cbd22d352fc59dfd5bf19de979b05bb5c7938/LICENSE). It identifies Attribution-ShareAlike 3.0 Unported. The card has no parsed top-level license field, so an automated metadata-only checker would miss this. Keep attribution and ShareAlike considerations visible before distributing adapted weights. Do not label WavLM Apache/MIT solely because related implementation code uses those licenses.

Model classification results should include their license tier alongside quality/runtime. Noncommercial SeamlessM4T/NLLB candidates, if later run, must remain outside the permissive-weight recommendation track.
