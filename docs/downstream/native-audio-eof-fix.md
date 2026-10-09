# Native audio EOF correction before model quality runs

The v1 large-v3 infrastructure attempt exposed a preprocessing defect before any candidate-quality measurement. libsndfile advertised 373,518 MP3 frames, but its decoder returned 373,248 frames and then an empty read while `.tell()` stayed below the advertised length. The old loop used `.tell() < len(audio)`, repeatedly resampled an empty array and consumed CPU without reaching the native model process. This is an audio-preparation failure, not evidence of large-v3 accuracy, Metal feasibility or model memory requirements. Preserve the original failed/timed-out v1 attempt and configuration unchanged.

`cpp_runtime._prepare_audio` now reads until the returned frame count is zero, checks that condition before channel pooling/resampling, and counts decoded frames for actual duration. A source that decodes zero frames fails explicitly. No decoder, duration tolerance, model weight, binary, dialect prompt, feature extractor, MT or Qwen source was changed. This helper is shared by whisper.cpp and NeMo preparation, so it is a meaningful native preprocessing revision.

Four regression controls passed: the exact advertised 373518/decoded 373248 stalled-tail boundary, nonempty advertised length with zero decoded output, multiple blocks with actual decoded duration, and sample-identical 16k PCM16 WAV roundtrip. The failing real MP3 prepared successfully in 0.937 seconds with the fix: 373,248 frames at 48 kHz = 7.776 seconds, producing 124,416 samples at 16 kHz. No native model was invoked by that preparation check.

The original 5.125-second VoxForge input from small, medium and Parakeet infrastructure probes was also prepared with the correction. All three PCM16 working WAVs remain byte-identical to their original probe files, SHA256 `027a171f7513979b3f06f95a1c5545d1b10a55fcddd5e2481b9d94af48ba103f`. Their prior WAV-only infrastructure observations remain labeled with their original source identity; no new neural result is inferred.

## Fresh unexecuted v2 protocols

New files are `configs/native-asr-dev.v2.json`, `configs/native-translation-dev.v2.json` and `configs/native-campaign.v2.json`. Original v1 file bytes are unchanged. The ASR and translation plans differ only in the relevant source/provenance metadata: code-source changes are exactly `cpp_runtime.py`, now SHA256 `fb0d25cfc5449531bf6c3889b9780c7fbf6a9a99c9137a251b2c53a8662db453`. Candidate identities, binary/library hashes, weights, cohort/split/reference identities, jobs and package versions match v1. Translation's OPUS checkpoint pin is unchanged.

The authoritative committed implementation is `b821d59`. Each v2 code-source digest was checked against that commit. Metadata generation ran from the main checkout while importing the already committed worker implementation; `prepared_code_commit` records that checkout, while the per-file source hashes and transition audit identify the actual implementation. Model execution must occur after integration, when those source hashes match the main checkout.

Retry under the existing compute-allocation rules with a **new campaign ID**:

```sh
PYTHONPATH=src .venv/bin/python -m ptdialect.native_campaign run configs/native-campaign.v2.json native-dev-002 --max-stages 1
```

This retains the same training clip, unquantized large-v3, Metal, beam 5, four threads, 180-second outer/native bounds and 10 GiB observed-tree RSS abort. The failed v1 result is retained; no tolerance or resource allowance was loosened. If the fresh probe succeeds and commits, continue the eight generic jobs with the v2 campaign and its immutable queue. Use `native-translation-dev.v2.json` explicitly for the future English pilot/MTstudy.

`results/infrastructure/native-audio-eof-fix.json` records actual preprocessing-only checks; `native-v2-source-transition.json` records unchanged v1/data/model/build identities and the additional Parakeet WAV comparison. Nineteen relevant model-free controls passed (four EOF, eight campaign/watchdog, seven native-adapter). No candidate quality score or large-v3 neural feasibility result was produced by this fix task.
