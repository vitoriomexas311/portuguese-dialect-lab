# Local audio inference

```sh
python -m ptdialect.inference recording.wav \
  --detector .artifacts/models/DETECTOR_RUN.joblib \
  --asr whisper-small --translator opusmt \
  --output .artifacts/inference/recording.json
```

Translation is optional: omit `--translator` for Portuguese transcription only. If `--output` is omitted, a unique path under gitignored `.artifacts/inference/` is chosen. Existing outputs are never overwritten. This entry point uses CPU because the current environment's MPS runtime failed native compatibility validation.

Only explicitly supplied **trusted local joblib** detector files are accepted; no remote detector download is implemented. Joblib deserialization can execute Python. Use the artifact produced by this repository's audited training run, not an arbitrary downloaded pickle.

## Data flow and model lifetimes

1. Read the detector's training condition and analyze the same prefix, capped at ten seconds. For a lexical/phonotactic detector, first generate its training-matched ASR/phone hypotheses from audio only. Close that provisional decoder before loading frozen feature encoders.
2. Extract label-blind features under the detector's pinned model revisions, run its trained head, align class columns, and apply a stored temperature if present. Restore extractor revision overrides afterward.
3. Return ranked probabilities over exactly the artifact's labels. Use its empirical abstention threshold if present; otherwise use an explicitly **unvalidated heuristic 0.8**. `--threshold` is an unvalidated override. Below threshold, return `unknown_or_unsupported` and use generic ASR.
4. Close the detector head, transcribe the **whole audio** in consecutive chunks of at most thirty seconds, then close the speech model. If requested, load the translator and translate those chunks in sequence.

Detection covers the initial prefix; the pipeline does not claim that a long recording or every speaker shares that dialect. Timestamps are source-audio chunk boundaries, not word alignments. Hard chunk boundaries can affect ASR quality; overlap/stitching is a separate experiment. Input audio supported by libsndfile is mono-averaged and resampled to 16 kHz. Unsupported formats fail explicitly rather than produce an empty success.

Closed-set confidence cannot prove geographic origin or reliably reject every unseen dialect. Output includes modeled labels and `open_set_guarantee: false`. A temperature fit is marked `stored_temperature_applied`; without one the result is `uncalibrated`. Neither status guarantees accuracy on new speech.

## Artifact compatibility

Required detector fields are `estimator`, `labels`, `feature`, `duration`, `code_commit`, `training_digest`, and `feature_revisions`. `feature_revisions` maps pretrained model IDs to immutable forty-character commit SHAs. An empty mapping is valid for purely acoustic descriptors. The integrated extractor must implement `MODEL_REVISIONS` overrides before strict pinned frozen-encoder inference is available.

Lexical/phone artifacts additionally record the actual training generator under `hypothesis_policy.asr_text` or `hypothesis_policy.phones`, containing `model_id`, `revision`, and, for ASR, `asr_name`. These come from local machine-hypothesis provenance. The detector's provisional decoder uses that exact checkpoint even when the final `--asr` choice differs. Reference text is never passed to this generator.

Unversioned artifacts fail by default. `--allow-unpinned` permits an explicit exploratory run and records warnings; it does not establish feature compatibility. Optional `feature_versions` and `feature_implementation_sha256` are compared with the runtime and differences produce visible compatibility warnings.

Optional `temperature` contains `T`; optional `abstention_threshold` contains `threshold`. A threshold of 1.01 intentionally abstains on every probability distribution. Invalid probabilities, temperatures and metadata fail with an inspectable checkpoint.

## Dialect conditioning policy

The default is generic Portuguese ASR with `conditioning_validated: false`. A detector label alone never activates a regional prompt or adapter. To activate conditioning, the artifact must carry `asr_policy` with:

- `validated: true` and a nonempty `validation_evidence` reference;
- `routes`: label → supported ASR adapter name, and/or `prompts`: label → training-derived lexical prompt;
- optional `default_asr` for prompt-only policies;
- `model_revisions`: ASR model ID → immutable checkpoint SHA used in validation.

An unpinned conditioning policy falls back to generic ASR. Abstention always uses generic ASR. Parakeet does not implement regional prompting and rejects such a policy. No policy is validated merely by setting this metadata: its evidence must demonstrate held-out downstream improvement in the research report.

## Evidence and verification

Local JSON checkpoints record input/audio artifact hashes, detector training commit/digest, inference commit and implementation hash, feature package versions/source hash, model identities, probabilities, calibration/threshold interpretation, chunk text and timing. Checkpoints are updated atomically after detection and each decoded/translated chunk. A later error leaves `status: failed` with completed chunks preserved; partial output is never labeled complete. Automatic resume is not implemented.

Control validation used mocked model adapters and real synthetic audio I/O: a 65-second stereo 8 kHz file was resampled and fully covered by `[0,30]`, `[30,60]`, `[60,65]` segments. Checks covered label/reference-blind feature inputs, generator checkpoint matching, unknown fallback, temperature/abstention, ASR release before translation, pin-override restoration, failure checkpoints and overwrite rejection. Immutable-SHA checks reject mutable model tags. `--help` was exercised. These checks establish orchestration behavior, not actual ASR, dialect or translation accuracy. Real model execution requires the coordinator's single-model compute slot.

Persisted orchestration controls are in `tests/test_inference.py`. Reproduce with `PYTHONPATH=src python -m unittest discover -s tests -p test_inference.py -v`. Five controls passed in the shared Python 3.11 environment; model adapters are mocked, and no quality score is inferred from their outputs.
