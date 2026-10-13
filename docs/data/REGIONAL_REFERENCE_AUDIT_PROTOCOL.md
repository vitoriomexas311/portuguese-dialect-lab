# Posthoc fine-region DEV source/reference audit

The shared Interior SP self-report subgroup shows high speaker-macro WER across all five existing generic ASR candidates. This authorizes a **DEV-only** data-quality investigation, not an inference that its accent is inherently difficult, a reference is wrong or a different model/threshold should be selected. Preserve every current score, source row, text normalization, label, split, route and calibration choice. Disposition is unchanged_full_benchmark.

Freeze the scope to `results/asr-conditioning/fine5-plan.v2.json`: exactly its 142 chosen whole 3–10-second DEV clips from 13 contributor proxies, the same seed42/max50-per-label order/digest and the five hash-bound generic prediction files. The v1/v2 plan change is a source-helper scope correction; it does not create another corpus or quality replication. Read no national/TEST/CoVoST/English study, no additional private worker output, and run no pretrained model/GPU/ASR. No subjective audio adjudication is performed by this audit.

Source code and literal fixtures must be committed before actual private auditing. The audit requires an explicit DEV-only authorization flag before any input access. Manifest lines with non-DEV split are skipped before JSON decoding. Reconstruct the balanced DEV subset and verify count/group/digest plus the full manifest byte hash without inspecting non-DEV reference fields. Verify each of the five specific committed report/prediction SHA bindings; require complete generic DEV provenance and exact prediction/reference/group alignment. Recompute the **existing** official WER with the unchanged `normalize_transcript`/`asr_metrics` functions only, as a source-integrity check. No alternate normalizer or revised published score is introduced.

Inspect whole-file headers and simple DSP for all 142 DEV clips: actual duration/sample rate, canonical audio hash, finite samples, mono mean-channel RMS/peak, absolute samples≥0.999, samples<0.0001 magnitude and 20ms frame RMS<0.001. These are near-fullscale/quiet numerical proxies, not verified clipping, VAD or linguistic silence. Record reference word count and words/second using the frozen normalizer. Group summaries are descriptive, with only two or three accounts per class; clip medians are explicitly clip summaries, not independent-speaker estimates.

Join only matching DEV filenames against the historical Common Voice validated TSV, then check sentence text/ID, supplied contributor ID, accent and variant. Retain vote counts where supplied. Matching source text proves the join is reproducible, not that the audio faithfully says it. Votes are volunteer metadata, not expert adjudication. Do not inspect source train/test lists or unrelated metadata rows’ text. All matching keys and text remain private.

Compare five machine outputs privately via symmetric word edit distance normalized by maximum token length. The predeclared ambiguity flag requires median pairwise discrepancy≤0.2 and all five reference WER≥0.5. Also count exact agreement of at least four normalized hypotheses. Machine agreement is not independent truth; shared errors, content, rare words and reference/recording ambiguity remain alternatives. Do not call consensus gold or replace a reference. Record per-account edit/reference-word totals and speaker-macro WER to locate concentration without attributing causality to a speech community.

Public outputs contain aggregate class/account-ordinal metrics and source SHA only, with no raw IDs, text, examples or audio. Detailed per-clip features, references, hypotheses and ambiguity flags remain ignored under `.artifacts/audits/`. Verify unchanged manifest/source metadata after the read-only operation. Existing official metrics/decisions remain intact. Any human Portuguese audio/reference review or altered benchmark requires a separate declared protocol/version; this audit cannot clean, remove, relabel, refit or reselect anything.

```sh
PYTHONPATH=src .venv/bin/python -m ptdialect.regional_reference_audit \
  --workspace /ABSOLUTE/ORIGINAL/RESEARCH/WORKTREE \
  --dev-audit-authorized
```
