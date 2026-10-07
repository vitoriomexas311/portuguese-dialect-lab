# Detector configurations D01–D30

The primary campaign has thirty preregistered **configurations across methodological families**, not thirty unrelated foundation models. Repeated seeds, regularization sweeps, failed jobs, and unrun configurations do not increase the completed-method count. The executable registry is `ptdialect.methods.METHODS`; a machine-readable snapshot is in `configs/methods.json`. `PRIMARY_METHOD_IDS` fixes D01–D30, while `SUPPLEMENTAL_METHOD_IDS` identifies subsequent additions. An unavailable primary method does not become completed because a supplemental method ran.

The [per-method implementation reference](registry/README.md) gives individual D01–D38 recipes, inputs, fitted parameters, hypotheses, limitations, primary sources, rights and reproduction commands.

## Shared estimator contract

`make_estimator(method_id, n_classes, seed)` returns an estimator supporting `fit(X, y)`, `predict_proba(X)`, and `predict(X)`. Targets must be integers `0..n_classes-1`, each represented in training. Probability column `k` corresponds to target `k`. Features and predictions preserve input row order. Train-only standardization and text vocabulary fitting occur inside estimators. Cached-representation methods keep encoders frozen. The separate [D35 LoRA study](lora-study.md) trains explicitly bounded adapters while keeping the pretrained base frozen. Ordinary neural heads run on CPU, use 30 epochs, Adam at 0.001, batch size 64, weight decay 0.001, and gradient clipping at 5; these are bounded screening recipes, not claims of converged optimum. External runner timeouts remain authoritative.

The input is a two-dimensional numeric array except D21/D22/D23, which accept a one-dimensional array of strings, and D25, which accepts an object array whose final column is machine-ASR text and preceding columns are numeric acoustics. Missing ASR/phone hypotheses must block extraction; reference transcripts must never be substituted. Log-mel arrays are flattened 64×128; XLS-R sequences are flattened 32×1024. The feature module defines late-fusion block boundaries.

Context methods must be explicitly prepared before fitting:

```python
est = make_estimator("D18", n_classes=3, seed=17)
est.fit_context(train_records)  # same rows and order as X/y
est.fit(X_train, y_train)
```

D36 requires matching training record IDs, contributor-group IDs and sorted string labels, using only that training context for its equal-label/equal-speaker weights. It fits weighted scalers and weighted logistic heads, then averages their probabilities equally. [Exact objective, invariants and limitations](registry/D36.md).

`fit_context` uses source/dataset metadata only for D17/D18/D20; no source identifier is passed to inference. D19 requires explicit `parent_label` or `country` metadata, consistent within each child label. It blocks if there are fewer than two parents or no parent has multiple children: two national-variety classes alone do not constitute a useful region hierarchy.

For D28/D30, call `set_unlabeled(X_train_pool)`. This pool must come exclusively from the training split and exclude the labeled seed rows. Every detector in the corresponding comparison receives the same labeled subset. Dev/test features and labels cannot be used for propagation, pseudo-labeling, or acquisition. D28 caps graph size at 6,000 total train examples and uses RBF label spreading with gamma `1/feature_width`, alpha 0.2, and 60 iterations. D30 adds predictions with confidence ≥0.90 for at most three rounds; record `pseudo_count_`, including zero.

For D29, call `set_augmented_features(X_augmented)` with a paired array matching training X exactly. The campaign may use explicitly recorded Gaussian **embedding perturbations**, e.g. 0.02 times training feature standard deviation. This is feature-space consistency, not an audio-augmentation robustness claim. The consistency term is 0.5 times squared probability distance. The perturbation recipe, seed and scale belong in run metadata.

Errors prefixed `blocked_data:` or `blocked_dependency:` indicate the configuration cannot currently run. Never silently replace it with a generic logistic head. The coordinator maps these errors to honest experiment statuses.

## What differs by configuration

| ID | Independent treatment or comparison | Main limitation |
|---|---|---|
| D01 | Class-conditional diagonal Gaussian mixtures over MFCC statistics; up to three components, covariance floor 0.05 | Generative assumptions and posterior overconfidence |
| D02 | RBF SVM over standardized MFCC statistics; C=3, balanced classes | Internal probability fitting costs additional work |
| D03 | Histogram gradient boosting over pitch/rhythm/voice descriptors; 100 rounds, 15 leaves | Some prosody extraction fails on unvoiced/noisy audio |
| D04 | Balanced random forest over combined acoustic descriptors; 160 trees | May exploit recording/channel differences |
| D05 | Two-dimensional 16/32-channel CNN over log-mel images | Small data may underfit or memorize sources |
| D06 | Dilated time convolution over mel channels with mean/std pooling | Shares input with D05 but temporal architecture differs |
| D07 | Linear classifier over frozen Wav2Vec2 features | English pretrained representation transfer is empirical |
| D08 | Linear classifier over frozen **mean-only** XLS-R frames | The common multilingual baseline |
| D09 | Linear classifier over frozen WavLM features | Weight license must be audited separately |
| D10 | Linear classifier over frozen HuBERT features | English pretrained representation transfer is empirical |
| D11 | Linear classifier over frozen Whisper encoder features | This does not use a native dialect token |
| D12 | XLS-R mean **and standard deviation**, versus D08 mean alone | A pooling configuration, not an independent backbone |
| D13 | Learn a softmax mixture of the last four XLS-R layer means | Four trainable layer weights plus classifier |
| D14 | Project 32 XLS-R time bins to 64 dimensions and learn attention pooling | Fixed bins may blur very short phonetic events |
| D15 | Cosine nearest class centroid with softmax scale 10 | Metric prototype classifier instead of learned discriminative head |
| D16 | 64-dimensional projection trained with class loss plus 0.2 supervised-contrastive loss | Batch must contain positive same-class pairs for contrastive term |
| D17 | PCA≤64 dimensions; training-source covariance whitening, pooled whitening at inference | Multiple sources and ≥3 clips per source required; source can confound class |
| D18 | Gradient-reversed source classifier on learned bottleneck; reversal strength 0.1 | Source invariance may suppress genuine dialect signal when confounded |
| D19 | Multiply parent probability by region-conditional probability | Requires a defensible multi-level taxonomy and sufficient classes |
| D20 | Group DRO over source×label; exponential group-loss update 0.01 | Noisy small groups can receive excessive importance |
| D21 | Machine-ASR character 2–5-gram TF-IDF, ≤30,000 features | Topic, spelling and transcription errors can dominate |
| D22 | Machine-ASR word unigram/bigram TF-IDF, ≤30,000 features | Closely related to D21 but tests lexical rather than subword signal |
| D23 | Audio-recognized phone 1–3-gram TF-IDF; whitespace tokenization preserves stress/combining IPA diacritics | Requires actual phone recognizer output; G2P from reference text is invalid |
| D24 | Train-fitted ≤64-cluster acoustic quantizer, unit 1–3-gram TF-IDF | Acoustic units are not verified linguistic phones |
| D25 | Joint numeric acoustics and character TF-IDF in one linear classifier | Same acoustic/text input as D26; joint feature scaling affects fit |
| D26 | Equal mean of independently fitted acoustic and character-text class probabilities | Fixed, uncalibrated fusion weights; report calibration separately |
| D27 | Equal mean of XLS-R, WavLM and Whisper head probabilities | More extraction cost; shared errors can limit ensemble gains |
| D28 | Train-pool graph label spreading | Transductive training graph, inductive predictions; graph budget applies |
| D29 | Supervised MLP plus paired embedding-perturbation consistency | Does not demonstrate audio-noise invariance |
| D30 | Confidence-filtered iterative pseudo-label self-training | Confidence is not ground truth; errors can reinforce themselves |

Logistic heads default to C=1 (text-only C=2), balanced class weights, and at most 400 optimizer iterations. The generic logistic/SVM adapter supports explicit recorded C overrides; [training-only grouped tuning](tuning.md) remains parameter selection within a method, not extra method count. Non-convergence warnings must be retained in logs. D17 is a training-domain whitening baseline, not a claim to implement target-adapted CORAL exactly. D18 and D20 only claim the explicit implemented objectives. No published Portuguese accuracy is implied by borrowing these methods.

## Supplemental configurations

**D31 — ECAPA speaker-representation probe.** A standard balanced logistic classifier over 192-dimensional embeddings from `speechbrain/spkrec-ecapa-voxceleb`. This tests a representation trained for speaker discrimination against content-oriented encoders. It was added after the primary D01–D30 implementation, before its own scored run, and has a separate supplemental ID. It does not replace or renumber D06 or any blocked primary method. Missing SpeechBrain or compatible weight-loading dependencies must produce an explicit blocked-dependency result.

The exact [weight card](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) identifies Apache-2.0 and VoxCeleb speaker training. Speaker embeddings can encode individual identity and recording channel; strict unseen-speaker evaluation is essential. A speaker-verification EER from that card is not Portuguese dialect accuracy. Because source recordings can correlate with geography, a strong in-corpus result requires source-held-out corroboration before broad geographic claims.

**D32–D34 — adaptive follow-ups.** After observing D09's strong development result, declare a WavLM shrinkage-LDA head, a WavLM nonlinear RBF-SVM head, and learned multi-encoder stacking with speaker-grouped out-of-fold meta training. These are separate supplemental configurations, not retrospectively added to the original preregistration. See [full recipes, references and validation controls](adaptive-followups.md). Encoder caches and primary IDs remain unchanged.

**D35–D38 — later adaptive comparisons.** [D35](registry/D35.md) tests bounded
Whisper encoder LoRA adaptation. [D36](registry/D36.md) changes the three-head
fusion training objective to equalize contributor-group and label weights.
[D37](registry/D37.md) probes the frozen Qwen3-ASR audio tower through an isolated
MLX worker. [D38](registry/D38.md) averages four independently fitted encoder
heads equally. Each has its own actual development evidence, source/resource
audit and negative outcomes. The four-head result improves the national
development point score but worsens the five-region score relative to D27;
it is not a uniformly better detector or independent worldwide validation.

## Evidence, source bias and selection

All models see identical eligible labels, speaker/session splits and duration conditions within a leaderboard. Report classifier-only latency separately from encoder/ASR-inclusive latency. The primary score is speaker-balanced macro-F1; acoustic mixtures and nearest prototypes can be poorly calibrated despite plausible accuracy. Source-label correlations, utterance duration and recording quality must accompany results. Train-group performance is not a replacement for held-out speakers.

Checkpoint source IDs are metadata for auditing, not evidence that a person's dialect is known. Demographic, nationality or country proxies must retain their actual provenance. Data with no reliable regional annotation cannot become regional ground truth through model guesses.

Methods D28–D30 use additional unlabeled train data and should be marked accordingly. Their primary comparator is D12 on the same labeled seed, not a fully labeled classifier. Any annotation-efficiency plots belong to the separate controlled active-learning protocol in CAMPAIGN.md.

## Primary references and license inventory

| Component | Primary source | Code/weights and limits to verify |
|---|---|---|
| XLS-R | [Meta model card](https://huggingface.co/facebook/wav2vec2-xls-r-300m), [paper](https://arxiv.org/abs/2111.09296) | Apache-2.0 weight card; pin exact revision; 16 kHz |
| Wav2Vec2 | [Meta model card](https://huggingface.co/facebook/wav2vec2-base) | Apache-2.0 card; pin exact revision; English pretraining |
| WavLM | [Microsoft model card](https://huggingface.co/microsoft/wavlm-base-plus), [card-linked official license](https://github.com/microsoft/UniSpeech/blob/main/LICENSE) | Card explicitly links CC-BY-SA 3.0 Unported; track attribution/share-alike separately from Apache/MIT components; do not silently relicense weights |
| HuBERT | [Meta model card](https://huggingface.co/facebook/hubert-base-ls960) | Apache-2.0 card; English pretraining |
| Whisper | [Official repository and model card](https://github.com/openai/whisper) | MIT; transcription, translation and language ID, not fine Portuguese dialect ID |
| ECAPA | [SpeechBrain weight card](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) | Apache-2.0 card; speaker recognition, not an accent-trained detector |
| Supervised contrastive learning | [Original paper](https://arxiv.org/abs/2004.11362) | Small-head adaptation here, not a reproduction of image results |
| Domain adversarial training | [Original paper](https://jmlr.org/papers/v17/15-239.html) | Implemented bottleneck/source objective; no paper performance inherited |
| Group DRO | [Original paper](https://arxiv.org/abs/1911.08731) | Source×label groups here; group identity provenance matters |
| Classical classifiers, TF-IDF, label spreading | [scikit-learn documentation](https://scikit-learn.org/stable/) | BSD-3-Clause library; data and upstream model rights remain separate |
| Active-learning diversity | [Core-set paper](https://arxiv.org/abs/1708.00489), [BADGE paper](https://arxiv.org/abs/1906.03671) | Selector baselines are distinct from D01–D30 detector count |

Dataset rights, model-weight rights, implementation licenses and redistribution rights are separate audit fields. A permissive code license cannot make research-only training audio redistributable. Do not commit raw audio, features or restricted transcripts to the repository.
