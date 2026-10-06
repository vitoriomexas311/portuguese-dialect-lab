"""Preregistered detectors; no failed configuration silently becomes another method."""
from __future__ import annotations

from .estimators import (
    AlignedLogistic, AcousticMixture, EstimatorAdapter, FeatureFusion,
    GroupedStacking, HierarchicalClassifier, NeuralHead, PrototypeClassifier, SemiSupervised,
    TextClassifier, UnitClassifier, MethodBlocked,
)

from .balanced_estimators import SpeakerBalancedFusion
from .four_encoder import FourEncoderFusion

PRIMARY_METHOD_IDS = tuple(f"D{i:02d}" for i in range(1, 31))
SUPPLEMENTAL_METHOD_IDS = ("D31", "D32", "D33", "D34", "D35", "D36", "D37", "D38")


def _method(name, family, feature, description):
    return dict(name=name, family=family, feature=feature, description=description)


METHODS = {
    "D01": _method("MFCC Gaussian mixtures", "classical", "mfcc", "One diagonal-covariance generative Gaussian mixture per class."),
    "D02": _method("MFCC RBF SVM", "classical", "mfcc", "Standardized MFCC statistics with nonlinear margin classification."),
    "D03": _method("Prosodic gradient boosting", "classical", "prosody", "Histogram gradient boosting over rhythm, pitch and voice features."),
    "D04": _method("Combined acoustic random forest", "classical", "acoustic", "Balanced random forest over concatenated acoustic descriptors."),
    "D05": _method("Log-mel CNN", "supervised_audio", "logmel", "Small two-dimensional convolutional network over 64 by 128 mel spectra."),
    "D06": _method("Log-mel TDNN", "supervised_audio", "logmel", "Dilated temporal convolution network with statistical pooling."),
    "D07": _method("Wav2Vec2 linear probe", "frozen_ssl", "wav2vec2", "Regularized multinomial linear probe on frozen pooled Wav2Vec2 representations."),
    "D08": _method("XLS-R linear probe", "frozen_ssl", "xlsr_mean", "Regularized multinomial linear probe on multilingual frozen XLS-R means."),
    "D09": _method("WavLM linear probe", "frozen_ssl", "wavlm", "Linear probe on frozen pooled WavLM representations; Portuguese transfer is unproven."),
    "D10": _method("HuBERT linear probe", "frozen_ssl", "hubert", "Linear probe on frozen pooled HuBERT representations."),
    "D11": _method("Whisper encoder linear probe", "frozen_ssl", "whisper", "Linear probe on encoder representations, not language-token dialect guesses."),
    "D12": _method("XLS-R statistical pooling", "temporal", "xlsr", "Frozen XLS-R frame means and standard deviations expose within-clip variability."),
    "D13": _method("Learned XLS-R layer weighting", "temporal", "xlsr_layers", "Trainable softmax mixture of last-four layer means plus linear head."),
    "D14": _method("XLS-R temporal attention", "temporal", "xlsr_sequence", "Trainable attention over 32 temporal bins of frozen XLS-R features."),
    "D15": _method("XLS-R nearest prototypes", "metric", "xlsr", "Cosine distance to standardized normalized class centroids."),
    "D16": _method("Supervised contrastive projection", "metric", "xlsr", "Small supervised-contrastive projection jointly trained with a class head."),
    "D17": _method("Train-source covariance alignment", "domain", "xlsr", "Whiten each training source toward common coordinates; pooled whitening for unseen input."),
    "D18": _method("Domain-adversarial bottleneck", "domain", "xlsr", "Gradient-reversed source classifier discourages source-identifying representations."),
    "D19": _method("Country to region hierarchy", "hierarchical", "xlsr", "Factorized parent probability times region-given-parent probability."),
    "D20": _method("Source-label group DRO", "domain", "xlsr", "Adaptive worst-group weighting over training source and label groups."),
    "D21": _method("ASR character n-grams", "lexical", "text_char", "Train-only character TF-IDF from machine ASR hypotheses."),
    "D22": _method("ASR word n-grams", "lexical", "text_word", "Train-only unigram/bigram TF-IDF from machine ASR hypotheses."),
    "D23": _method("Recognized phone n-grams", "phonotactic", "phone_ngram", "Recognized audio phone sequences; no transcript-to-phone surrogate."),
    "D24": _method("Acoustic-unit n-grams", "phonotactic", "xlsr_sequence", "Train-only MiniBatchKMeans on XLS-R bins followed by unit n-gram TF-IDF."),
    "D25": _method("Early acoustic-text fusion", "fusion", "acoustic_text", "Joint standardized acoustic and train-fitted ASR text feature classifier."),
    "D26": _method("Late acoustic-text fusion", "fusion", "acoustic_text", "Equal-weight mean of independently trained acoustic and ASR character-text probabilities."),
    "D27": _method("Late multi-encoder fusion", "fusion", "multi_encoder", "Equal-weight mean of independent XLS-R, WavLM and Whisper heads."),
    "D28": _method("Train-pool graph propagation", "semi_supervised", "xlsr", "RBF label spreading using labeled train data and explicitly supplied unlabeled train pool."),
    "D29": _method("Paired feature-perturbation consistency", "semi_supervised", "xlsr", "Small head with supervised and paired-embedding-perturbation prediction consistency losses; not audio augmentation."),
    "D30": _method("Confidence-filtered self-training", "semi_supervised", "xlsr", "Iterative high-confidence pseudo-label additions from explicitly supplied train pool."),
    "D31": _method("ECAPA speaker-representation probe", "supplemental_speaker", "ecapa", "Supplemental linear probe on 192-dimensional frozen ECAPA speaker embeddings; not a pretrained dialect detector."),
    "D32": _method("WavLM shrinkage LDA", "supplemental_generative", "wavlm", "Adaptive generative shared-covariance discriminant with automatic covariance shrinkage on frozen WavLM features."),
    "D33": _method("WavLM RBF SVM", "supplemental_nonlinear", "wavlm", "Adaptive nonlinear kernel classification on frozen WavLM features; distinct from a regularization sweep of its linear probe."),
    "D34": _method("Speaker-grouped learned encoder stacking", "supplemental_fusion", "multi_encoder", "Meta-logistic fusion trained on three-fold speaker-grouped out-of-fold XLS-R/WavLM/Whisper training probabilities; no development weighting."),
    "D35": _method("Whisper encoder LoRA detector", "supplemental_encoder_adaptation", "whisper_audio_lora", "Throughput-gated end-to-end detection: rank-8 q/v LoRA in last two Whisper encoder layers, frozen base and trainable mean/std class head; use lora_study CLI."),
    "D36": _method("Speaker-balanced multi-encoder fusion", "supplemental_training_objective", "multi_encoder", "Equal-weight XLS-R/WavLM/Whisper fusion with train-only equal-label/equal-speaker weighted scaling and logistic loss."),
    "D37": _method("Qwen3-ASR audio-tower linear probe", "supplemental_foundation", "qwen_encoder", "Adaptive frozen official Qwen0.6B projected audio-tower valid-token mean/std through isolated community MLX runtime, with standard train-only linear probe."),
    "D38": _method("Fixed four-encoder probability fusion", "supplemental_fusion", "multi_encoder_qwen", "Adaptive runnable equal vote of independently scaled C1 balanced linear heads over frozen XLS-R/WavLM/Whisper/Qwen; no weight search or new foundation-model family."),
}


def make_estimator(method_id: str, n_classes: int, seed: int = 17):
    """Return fit/predict_proba estimator with probabilities in integer class order.

    Context-dependent methods expose fit_context(records), set_unlabeled(X), or
    set_augmented_features(X), documented in docs/methods/README.md.
    """
    if method_id not in METHODS:
        raise ValueError(f"Unknown method {method_id!r}")
    if n_classes < 2:
        raise ValueError("At least two classes are required")
    if method_id == "D01":
        return AcousticMixture(n_classes, seed)
    if method_id in {"D02", "D03", "D04"}:
        return EstimatorAdapter(n_classes, seed, {"D02": "svm", "D03": "boost", "D04": "forest"}[method_id])
    if method_id in {"D05", "D06", "D13", "D14", "D16", "D18", "D20", "D29"}:
        return NeuralHead(n_classes, seed, method_id)
    if method_id == "D15":
        return PrototypeClassifier(n_classes, seed)
    if method_id == "D17":
        return AlignedLogistic(n_classes, seed)
    if method_id == "D19":
        return HierarchicalClassifier(n_classes, seed)
    if method_id in {"D21", "D22", "D23"}:
        return TextClassifier(n_classes, seed, {"D21": "char", "D22": "word", "D23": "phone"}[method_id])
    if method_id == "D24":
        return UnitClassifier(n_classes, seed)
    if method_id in {"D25", "D26", "D27"}:
        return FeatureFusion(n_classes, seed, method_id)
    if method_id in {"D28", "D30"}:
        return SemiSupervised(n_classes, seed, method_id)
    if method_id == "D32":
        return EstimatorAdapter(n_classes, seed, "lda")
    if method_id == "D33":
        return EstimatorAdapter(n_classes, seed, "svm")
    if method_id == "D34":
        return GroupedStacking(n_classes, seed)
    if method_id == "D36":
        return SpeakerBalancedFusion(n_classes, seed)
    if method_id == "D38":
        return FourEncoderFusion(n_classes, seed)
    if method_id == "D35":
        raise MethodBlocked("blocked_dependency: D35 requires allocated lora_study smoke/train CLI; no cached-head substitution")
    return EstimatorAdapter(n_classes, seed, "logistic")
