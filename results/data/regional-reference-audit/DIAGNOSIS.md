# Interior SP outlier diagnosis: support concentration

The high Interior SP speaker-macro WER is concentrated in one account with **one six-word DEV clip**. The other account has 20 clips/170 reference words. The official metric weights the two accounts equally, so that single clip supplies **50% of the class weight and 10% of the five-label speaker-then-label macro weight**. It is only 1/21 of this class’s clips and 1/142 of all DEV clips. This is metric sensitivity to sparse account support, not an accent-wide difficulty finding.

![Account support and unchanged original WER](account-concentration.png)

| Existing model | One-clip account WER | Twenty-clip account WER | Original two-account mean |
|---|---:|---:|---:|
| Whisper large-v3 | 1.6667 | 0.0706 | 0.8686 |
| Whisper medium | 1.0000 | 0.0824 | 0.5412 |
| Whisper small | 1.0000 | 0.0941 | 0.5471 |
| Parakeet | 1.5000 | 0.0235 | 0.7618 |
| Qwen3-ASR | 1.3333 | 0.0824 | 0.7078 |

All 142 DEV audio hashes and headers passed; all 142 matched source sentence text, sentence ID, contributor key, accent and variant exactly. No replacement-character, nonwhitespace-control, markup, line-break, digit or declared reference-rate (>6 words/s) flag occurred. The Interior SP source rows have 2–4 upvotes and zero downvotes, which are volunteer votes rather than expert reference adjudication. These checks find no join/header/format error; they cannot establish that a recording faithfully says its supplied sentence.

The single-clip account has RMS 0.311, versus mean 0.053 for the twenty-clip account; it is not a near-zero-volume case. Whole-class quiet/fullscale proxies and the other labels are retained in [source tables](source-tables.json). Higher amplitude is not proof of noise, clipping, multiple voices or an incorrect reference; no subjective listening/semantic adjudication was performed.

The declared high-machine-agreement/reference-disagreement flag found zero Interior SP clips and two clips elsewhere (one Mineiro, one Carioca). Across the Interior SP class, 14/21 clips have at least four exactly agreeing normalized hypotheses. Machine agreement can reflect shared errors, while model disagreement can reflect content, recording or vocabulary. Neither is ground truth. All possible examples remain private and unadjudicated; no source sentence or machine output is published.

**Disposition remains unchanged_full_benchmark.** No alternate score with the difficult clip removed is calculated. Every original model WER, selection, route, normalization and calibration remains untouched. A future Portuguese-proficient human audio/reference review would need a separately declared, versioned procedure; even a corrected future cohort would not retroactively improve these frozen results.

The [full audit](README.md), [aggregate source tables](source-tables.json) and [QA](qa.json) preserve the five complete existing model outputs’ source identities, DSP/source/word-length summaries and anonymous account edit concentration for all classes. The script reads this committed aggregate only; it does not open private text/audio or run a model.
