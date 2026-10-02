# Literature map and limits of transfer

Research checked against primary papers, author model cards and official library documentation on 2026-12-01. These sources motivate hypotheses and implementation choices. They do not establish that a particular configuration is optimal for Portuguese or validate this campaign's results.

## Mechanisms behind the registry

| Configurations | Mechanism and primary source | What this campaign actually tests |
|---|---|---|
| D01 | [Gaussian mixture documentation](https://scikit-learn.org/stable/modules/mixture.html) | Separate class densities over acoustic summary features; not a frame-level GMM-UBM/i-vector system |
| D02 | [Support-vector classification](https://scikit-learn.org/stable/modules/svm.html) | A nonlinear kernel head on handcrafted acoustics |
| D03/D04 | [Gradient boosting and random forests](https://scikit-learn.org/stable/modules/ensemble.html) | Different tree ensembles and feature families; changes in classifier and input prevent a pure one-factor comparison |
| D05/D06 | [PyTorch convolution operators](https://docs.pytorch.org/docs/stable/nn.html#convolution-layers) | Small spectral CNN versus dilated temporal CNN; custom screening baselines, not a reproduced published Portuguese recognizer |
| D07 | [Wav2Vec2 paper](https://arxiv.org/abs/2006.11477) | Frozen pretrained representations with a small supervised dialect head, not full ASR fine-tuning |
| D08/D12–D14 | [XLS-R paper](https://arxiv.org/abs/2111.09296) | Multilingual representation transfer plus mean/statistical/layer/temporal pooling comparisons |
| D09 | [WavLM paper](https://arxiv.org/abs/2110.13900) | Frozen transfer from its speech-pretraining objectives; no assumption that speaker-aware pretraining isolates regional accents |
| D10 | [HuBERT paper](https://arxiv.org/abs/2106.07447) | Frozen transfer from masked hidden-unit prediction |
| D11 | [Whisper paper](https://arxiv.org/abs/2212.04356) | Encoder representations from multilingual ASR training; its Portuguese language identifier is not a regional classifier |
| D12/D14 | [Attentive statistics pooling](https://www.isca-archive.org/interspeech_2018/okabe18_interspeech.html) | Motivates temporal statistics and learned importance. D14 implements weighted means of projected bins, not the paper's complete attentive mean-and-standard-deviation speaker model |
| D15 | [Nearest-centroid classifier documentation](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.NearestCentroid.html) | Normalized centroid/cosine classifier with an explicit softmax temperature; a custom variant rather than sklearn's exact default decision rule |
| D16 | [Supervised contrastive learning](https://arxiv.org/abs/2004.11362) | Adds a small supervised contrastive term to classification of frozen embeddings; does not inherit image-benchmark improvements |
| D17 | [Covariance estimation documentation](https://scikit-learn.org/stable/modules/covariance.html) | Regularized source-specific whitening in a bounded PCA space. This is a custom source-normalization experiment, not an exact reproduction of target-adapted CORAL |
| D18 | [Domain-adversarial training](https://jmlr.org/papers/v17/15-239.html) | Reversed source-classifier gradients encourage source invariance in training; no held-out target-domain audio is used |
| D19 | [Multiclass classification background](https://scikit-learn.org/stable/modules/multiclass.html) | Explicitly factorized parent and child classifiers using a curated taxonomy; the particular geographic hierarchy is a research design choice |
| D20 | [Group DRO](https://arxiv.org/abs/1911.08731) | Dynamically emphasizes high-loss source×label training groups; a small-head adaptation with its own regularization recipe |
| D21–D23 | [Text TF-IDF and n-grams](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction) | Character, word or recognized-phone sequences with train-only vocabularies; ASR hypotheses and phone recognizer output must be distinguished from reference transcripts |
| D24 | [HuBERT](https://arxiv.org/abs/2106.07447), [MiniBatchKMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.MiniBatchKMeans.html) | A train-fitted quantizer of frozen temporal representations followed by unit-sequence counts; this does not retrain HuBERT or prove unit-to-phone equivalence |
| D25–D27 | [Ensemble voting documentation](https://scikit-learn.org/stable/modules/ensemble.html#voting-classifier) | Early acoustic/text feature fusion and fixed-weight late probability averages; no validation-trained stacking or learned calibration is silently added |
| D28/D30 | [Semi-supervised learning documentation](https://scikit-learn.org/stable/modules/semi_supervised.html) | Graph propagation versus explicit confidence-filtered pseudo-label iteration, using only an unlabeled training pool |
| D29 | [Pi-model/Temporal Ensembling paper](https://arxiv.org/abs/1610.02242) | Feature-perturbation consistency with paired embedding noise; not a faithful temporal-ensemble or audio-augmentation reproduction |
| D31 supplemental | [SpeechBrain ECAPA card](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb), [ECAPA paper](https://arxiv.org/abs/2005.07143) | Frozen 192-dimensional speaker representations with an independently trained dialect probe |

## Dialect-specific evidence that changes interpretation

**Accent identification is a separate supervised problem.** [Deng et al., Interspeech 2021](https://www.isca-archive.org/interspeech_2021/deng21b_interspeech.html) study self-supervised representations for both accent identification and accented ASR. This motivates testing shared representations and downstream effects separately. Their architecture/loss is not implemented here, and their results cannot establish Portuguese coverage.

**Speaker identity is a serious shortcut.** [Kuparinen, VarDial 2026](https://aclanthology.org/2026.vardial-1.3/) compares speaker-dependent and speaker-independent dialect identification/transcription partitions for Finnish and Norwegian. Identification is strongly affected by speaker bias; pitch/noise/voice changes do not provide a universal remedy. Here, split connected speaker/session groups before segmentation, retain one-person cluster weights, and require independent speakers. D31 makes this concern especially visible; a speaker representation is a candidate feature, not evidence that it encodes dialect alone.

**Confusion can reflect real overlap.** [Fischbach, Lameli and Flek, DialRes 2026](https://aclanthology.org/2026.dialres-1.9/) analyze German dialect confusion over speaker-disjoint splits and relate errors to speaker diversity, geographic and linguistic proximity, and self-assessment. The practical inference for this campaign is to report per-class confusion and uncertainty alongside aggregate scores, while treating Portuguese varieties as a potentially overlapping continuum. Their German scores are not Portuguese performance targets.

**Linguistically localized evidence may outperform a generic embedding on some tasks.** [Leite, Valadares and Biscainho, 2026 preprint](https://arxiv.org/abs/2605.30457) proposes regional accent landmarks and a ZIPA phoneme-based aligner for Brazilian Portuguese. It is a promising future direction beyond whole-utterance probes. A future landmark detector would need audited aligner implementation/weights, predeclared phonetic events, actual audio-derived event boundaries, a missing-event policy, and train-only feature normalization. It must be evaluated on the same speaker/source splits. D23 phone n-grams and D24 clustered units do **not** reproduce this landmark method. No landmark detector is counted as implemented or tried; D32 was subsequently assigned to the separate adaptive WavLM-LDA candidate.

**Unsupervised clusters are not automatically dialect labels.** [Acoustic Analysis and Unsupervised Clustering of Brazilian Portuguese Accents](https://www.mdpi.com/2624-599X/8/3/60) examines Nordestino/Paulistano material from TTBAcc and notes potential confounding from speaker characteristics and recording conditions. Its raw data availability is on request. This motivates exploratory acoustic plots, not creating region labels from arbitrary clusters or treating an accessible paper as permission to redistribute its audio.

## Active-learning sources and claims

[Core-set acquisition](https://arxiv.org/abs/1708.00489) supplies a geometric coverage baseline. [BADGE](https://arxiv.org/abs/1906.03671) combines uncertain predictions with diversity in gradient space. The campaign's projected and capped BADGE selector is an approximation and must be named accordingly. Entropy, margin, committee disagreement and random selection are companion controls; changing the selector does not create a new D01–D30 detector architecture.

Hidden-label simulation estimates how selection would behave against an existing annotation oracle. It does not validate annotation quality or show that a human can label previously undocumented dialects from a short clip. When each corpus label is constant per speaker, multiple acquired clips from that speaker do not constitute independent new dialect annotations. Report whether acquisition is clip-level or speaker-group-level, charge the corresponding audio budget consistently, and avoid claiming real annotation-cost reductions from a clip-only simulation.

For every comparison distinguish source-corpus generalization, unseen-speaker generalization, new-geographic-region generalization, and transcription/translation accuracy. They require different evidence. More clips from the same speakers cannot substitute for more independent speakers, and two national varieties cannot establish a thirty-regional-variety result.
