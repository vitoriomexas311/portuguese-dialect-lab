# Downstream ASR and English translation

Dialect detection is independently scored. A successful classifier is not evidence that conditioning improves transcription. Compare **no dialect**, **predicted dialect** and **reference/oracle dialect** on the same held-out recordings. Choose routing and prompts only on training/development data. Inference must never read a record's reference dialect label.

## Local adapters

`ptdialect.downstream.ASRAdapter` supports Whisper small, medium, large-v3 and turbo through Transformers. Portuguese language is fixed. `task=translate` is supported for non-turbo Whisper only. An optional Parakeet adapter uses registered Transformers AutoModel support; incompatible installed versions fail rather than substitute Whisper. The Parakeet adapter rejects unimplemented dialect prompting.

`TranslationAdapter('opusmt')` uses Helsinki-NLP/opus-mt-ROMANCE-en. It refuses overlong inputs instead of silently truncating them. Both adapters use immutable resolved model SHAs, deterministic decoding and an explicit device. Models are disposed sequentially so the text translator loads only after the speech model is released.

Whisper supplies one Portuguese language token, not 30 Portuguese dialect tokens. A regional prompt is experimental lexical context, not a built-in dialect switch. The caller may supply a mapping of recording IDs to prompts derived from a prediction or declared oracle ablation. Do not include reference transcript content in a prompt.

## Bounded benchmark

```sh
python -m ptdialect.downstream MANIFEST.jsonl .artifacts/downstream/RUN_ID --asr whisper-small --translator opusmt --split dev --limit 10 --device cpu
```

The benchmark consumes the same first-10-second audio condition as dialect feature extraction. It separates model load, one-record warmup and measured inference, and records processed duration, real-time factor, immutable model identity, code commit and whole-process peak resident memory. Cache timing is never substituted for inference timing. The warmup is an infrastructure/performance action, not an independent quality observation.

Full-recording transcripts do not align with clipped speech. Consequently records longer than ten seconds retain qualitative predictions but are excluded from reference metrics. To score long recordings, first provide verified short segments and aligned references. Refuse duplicate run directories rather than overwrite evidence.

Outputs are local `predictions.jsonl` (includes reference text and must not be committed without redistribution clearance) and `report.json`. No benchmark has been run merely because this implementation exists. Record installed runtime versions with the overarching experiment environment lock.

## Accuracy evidence

- ASR: raw WER, normalized WER and normalized CER. Normalization preserves accents/numbers, lowercases Unicode NFC text and removes punctuation. Report insertion/deletion/substitution analysis in the overarching study and aggregate by speaker/dialect, not just clip count.
- English: use `--english-references-human` only after checking that the supplied English references are genuine human ground truth. Without that flag, translation is explicitly unmeasured, even when a reference field exists.
- Translation scoring uses SacreBLEU with signature and chrF++ (word order two). Do not create ground truth with the translator being evaluated.
- End-to-end isolation: compare translation from ASR text with translation from gold Portuguese transcripts; the current benchmark implements the ASR cascade, while gold-text evaluation must be a separately declared experiment.
- Plot predicted versus oracle/no-dialect WER, WER by classifier confidence, per-dialect results with speaker-cluster confidence intervals, quality/latency frontiers and translation quality versus ASR errors.

Do not evaluate model variants or route selection against frozen test labels. Report unsupported dialects, hallucinated speech on silence, and changes that improve a majority variety while harming minority varieties.
