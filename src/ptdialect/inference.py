"""Trusted local detector → full-file Portuguese ASR → optional English text.

Use ``python -m ptdialect.inference --help``. Joblib can execute Python code:
only supply a locally trained, trusted artifact, never a downloaded pickle.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import gc
import hashlib
import json
import os
import platform
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np

from .downstream import ASRAdapter, ASR_MODELS, TranslationAdapter, TRANSLATION_MODELS
from . import features
from .features import SAMPLE_RATE
from .extended_features import build_features
from .phones import PhoneAdapter, PHONE_MODEL

SILENCE_RMS_THRESHOLD = 1e-6  # -120 dBFS: conservative numerical-silence gate, not a speech VAD.


def waveform_rms(samples):
    return float(np.sqrt(np.mean(np.asarray(samples, dtype=np.float64) ** 2)))


def detection_window(path, seconds):
    """Choose first non-negligible-energy window; no language/speaker inference."""
    first = None
    for start, end, samples in iter_audio_chunks(path, seconds):
        if first is None:
            first = (start, end, samples)
        if waveform_rms(samples) > SILENCE_RMS_THRESHOLD:
            return start, end, samples
    return first


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _immutable_revision(value) -> bool:
    return isinstance(value, str) and len(value) == 40 and all(c in "0123456789abcdef" for c in value)


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".inference-")
    try:
        with os.fdopen(handle, "w") as stream:
            json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def iter_audio_chunks(path: str | Path, seconds: float = 30):
    """Yield (start, end, mono16k samples) with source-frame segment timestamps."""
    import librosa
    import soundfile as sf
    if not np.isfinite(seconds) or not 0 < seconds <= 30:
        raise ValueError("Audio chunk duration must be positive and at most 30 seconds")
    with sf.SoundFile(path) as stream:
        rate = stream.samplerate
        frames = max(1, int(round(seconds * rate)))
        decoded=0
        while True:
            block = stream.read(frames=frames, dtype="float32", always_2d=True)
            if not len(block):
                break  # MP3 headers can advertise padding beyond the decoder's EOF.
            start=decoded/rate
            decoded+=len(block)
            end=decoded/rate
            y = block.mean(axis=1)
            if not np.isfinite(y).all():
                raise ValueError("Audio contains non-finite samples")
            if rate != SAMPLE_RATE:
                y = librosa.resample(y, orig_sr=rate, target_sr=SAMPLE_RATE)
            yield start, end, np.asarray(y, dtype=np.float32)
        if not decoded:
            raise ValueError("Audio file contains no decoded frames")


def load_detector(path: str | Path) -> tuple[dict, str]:
    """Load an explicitly supplied trusted local joblib file; no remote fetching."""
    import joblib
    path = Path(path).expanduser().resolve()
    if not path.is_file() or path.suffix != ".joblib":
        raise ValueError("Detector must be a trusted local .joblib file")
    artifact = joblib.load(path)
    required = {"estimator", "labels", "feature", "duration", "code_commit", "training_digest"}
    if not isinstance(artifact, dict) or required - artifact.keys():
        raise ValueError("Detector is missing required training metadata")
    labels = artifact["labels"]
    if not isinstance(labels, list) or len(labels) < 2 or len(set(labels)) != len(labels):
        raise ValueError("Detector labels must be a unique list with at least two entries")
    duration = float(artifact["duration"])
    if not np.isfinite(duration) or not 0 < duration <= 10:
        raise ValueError("Detector training condition must be positive and at most ten seconds")
    if not hasattr(artifact["estimator"], "predict_proba"):
        raise ValueError("Detector estimator has no probability interface")
    return artifact, _sha(path)


def _probabilities(artifact: dict, matrix: np.ndarray) -> tuple[np.ndarray, dict]:
    estimator = artifact["estimator"]
    labels = artifact["labels"]
    raw = np.asarray(estimator.predict_proba(matrix), dtype=float)
    if hasattr(estimator, "classes_"):
        columns = np.asarray(estimator.classes_)
        if columns.dtype.kind not in "iu" or len(set(columns.tolist())) != len(columns) or (columns < 0).any() or (columns >= len(labels)).any():
            raise ValueError("Detector class columns are incompatible with integer label order")
        aligned = np.zeros((len(matrix), len(labels)))
        aligned[:, columns] = raw
        raw = aligned
    if raw.shape != (1, len(labels)) or not np.isfinite(raw).all() or (raw < 0).any() or (raw > 1).any() or not np.allclose(raw.sum(axis=1), 1):
        raise ValueError("Detector returned invalid probabilities")
    calibration = artifact.get("temperature")
    status = {"status": "uncalibrated", "temperature": None,
              "claim": "closed-set model probabilities; confidence is not a correctness guarantee"}
    if calibration is not None:
        if not isinstance(calibration, dict) or "T" not in calibration:
            raise ValueError("Stored temperature metadata must contain T")
        T = float(calibration["T"])
        if not np.isfinite(T) or T <= 0:
            raise ValueError("Stored temperature must be positive and finite")
        with np.errstate(divide="ignore"):
            logits = np.log(raw) / T
        logits -= logits.max(axis=1, keepdims=True)
        raw = np.exp(logits)
        raw /= raw.sum(axis=1, keepdims=True)
        status.update(status="stored_temperature_applied", temperature=T,
                      claim="empirical artifact calibration applied; no new-audio accuracy guarantee",
                      artifact_metadata=calibration)
    return raw[0], status


def _threshold(artifact: dict, override: float | None) -> tuple[float, str]:
    stored = artifact.get("abstention_threshold")
    if override is not None:
        value, status = float(override), "user_override_unvalidated"
    elif stored is not None:
        if not isinstance(stored, dict) or "threshold" not in stored:
            raise ValueError("Stored abstention metadata must contain threshold")
        value, status = float(stored["threshold"]), "stored_empirical_threshold"
    else:
        value, status = .8, "default_heuristic_unvalidated"
    if not np.isfinite(value) or not 0 <= value <= 1.01:
        raise ValueError("Abstention threshold must lie between zero and 1.01")
    return value, status


def _pinning(artifact: dict, feature: str, allow_unpinned: bool) -> tuple[dict, dict | None, list[str]]:
    warnings = []
    pins = artifact.get("feature_revisions")
    if not isinstance(pins, dict):
        if not allow_unpinned:
            raise ValueError("Unversioned detector: feature_revisions missing; retrain/backfill or explicitly use --allow-unpinned")
        pins = {}
        warnings.append("Detector has no frozen-feature revision manifest; reproducibility unvalidated")
    if any(not isinstance(k, str) or not _immutable_revision(v) for k, v in pins.items()):
        raise ValueError("feature_revisions must map model IDs to immutable 40-character commit SHAs")
    names = {"multi_encoder": ["xlsr", "wavlm", "whisper"], "acoustic_xlsr": ["xlsr"],
             "multi_encoder_qwen": ["xlsr", "wavlm", "whisper"]}.get(feature)
    if names is None:
        base = "xlsr" if feature.startswith("xlsr_") else feature
        names = [base] if base in features.MODELS else []
    required = [features.MODELS[n] for n in names]
    if feature in {"qwen_encoder", "multi_encoder_qwen"}:
        from .mlx_features import MODEL_ID, validate_pin
        if MODEL_ID not in pins:
            raise ValueError("Qwen detector requires its explicitly saved immutable checkpoint pin")
        validate_pin(pins)
        required.append(MODEL_ID)
    if feature == "multi_encoder_qwen" and any(model not in pins for model in required):
        raise ValueError("D38 requires explicitly saved immutable pins for all four encoders")
    missing = [m for m in required if m not in pins]
    if missing and not allow_unpinned:
        raise ValueError(f"Detector lacks required frozen-feature checkpoint pins: {missing}")
    if missing:
        warnings.append(f"Unpinned frozen feature models resolve current weights: {missing}")
    if required and not hasattr(features, "MODEL_REVISIONS") and not allow_unpinned:
        raise ValueError("This extractor version does not support model revision overrides; update the integrated extractor")
    hypothesis = None
    kind = "asr_text" if feature in {"text_char", "text_word", "acoustic_text"} else "phones" if feature == "phone_ngram" else None
    if kind:
        policy = artifact.get("hypothesis_policy", {})
        candidate = policy.get(kind) if isinstance(policy, dict) else None
        if not isinstance(candidate, dict):
            if not allow_unpinned:
                raise ValueError(f"Detector requires training hypothesis_policy[{kind!r}]")
            candidate = {}
            warnings.append(f"Missing training {kind} generator policy; detector feature compatibility unvalidated")
        hypothesis = dict(candidate)
        if kind == "asr_text":
            name = hypothesis.get("asr_name", "whisper-small")
            if name not in ASR_MODELS:
                raise ValueError("Training hypothesis policy names an unsupported ASR")
            expected_id = ASR_MODELS[name]
            hypothesis["asr_name"] = name
        else:
            expected_id = PHONE_MODEL
        if hypothesis.get("model_id", expected_id) != expected_id:
            raise ValueError("Training hypothesis model ID conflicts with its supported adapter")
        hypothesis["model_id"] = expected_id
        revision = hypothesis.get("revision") or pins.get(expected_id)
        if revision is None and not allow_unpinned:
            raise ValueError(f"Training hypothesis generator {expected_id} is unpinned")
        if revision is not None and not _immutable_revision(revision):
            raise ValueError("Training hypothesis generator revision is not an immutable commit SHA")
        if revision is not None and expected_id in pins and pins[expected_id] != revision:
            raise ValueError("Hypothesis and frozen-feature revision manifests conflict")
        hypothesis["revision"] = revision
        if revision is None:
            warnings.append(f"Training hypothesis generator {expected_id} resolves current weights")
    return pins, hypothesis, warnings


def _asr_policy(artifact: dict, accepted: str | None, generic: str) -> tuple[str, str | None, dict]:
    policy = artifact.get("asr_policy")
    if accepted is None:
        return generic, None, {"status": "generic_after_abstention", "conditioning_validated": False}
    if not isinstance(policy, dict) or policy.get("validated") is not True or not policy.get("validation_evidence"):
        return generic, None, {"status": "generic_conditioning_not_validated", "conditioning_validated": False}
    routes, prompts = policy.get("routes", {}), policy.get("prompts", {})
    if not isinstance(routes, dict) or not isinstance(prompts, dict):
        raise ValueError("Validated ASR policy routes/prompts must be dictionaries")
    model, prompt = routes.get(accepted, policy.get("default_asr", generic)), prompts.get(accepted)
    if model not in ASR_MODELS or (prompt is not None and not isinstance(prompt, str)):
        raise ValueError("Validated ASR policy requests unsupported model/prompt")
    if model == "parakeet" and prompt:
        raise ValueError("Parakeet dialect prompting is unsupported")
    used = accepted in routes or bool(prompt)
    revision = policy.get("model_revisions", {}).get(ASR_MODELS[model])
    if used and not _immutable_revision(revision):
        return generic, None, {"status": "generic_conditioning_policy_unpinned", "conditioning_validated": False}
    return model, prompt, {"status": "validated_artifact_policy" if used else "generic_no_policy_for_label",
                           "conditioning_validated": used, "validation_evidence": policy["validation_evidence"],
                           "model_revision": revision}


def run(audio_path: str | Path, detector_path: str | Path, output_path: str | Path, *,
        asr_name: str = "whisper-small", translator: str | None = None,
        threshold: float | None = None, device: str = "cpu",
        cache_dir: str | Path = ".artifacts/features", allow_unpinned: bool = False,
        pipeline_policy: str | Path | None = None) -> dict:
    """Process one complete file, retaining an atomic local checkpoint on failure."""
    audio_path, output = Path(audio_path).expanduser().resolve(), Path(output_path).expanduser()
    if not audio_path.is_file():
        raise ValueError("Audio file does not exist")
    if output.exists():
        raise FileExistsError("Inference output exists; choose a new output path")
    if asr_name not in ASR_MODELS or (translator is not None and translator not in TRANSLATION_MODELS):
        raise ValueError("Unsupported ASR/translation adapter")
    if device != "cpu":
        raise ValueError("Current local inference supports CPU; MPS failed native compatibility validation")
    selected_policy = None
    if pipeline_policy is not None:
        if translator is not None:
            raise ValueError('Frozen pipeline policy specifies translation; omit a manual translator override')
        from .pipeline_policy import load_policy
        selected_policy = load_policy(pipeline_policy)
    started = time.monotonic()
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = None
    report = {"status": "running", "stage": "loading_detector", "input_audio_sha256": _sha(audio_path),
              "code_commit": commit, "implementation_sha256": _sha(Path(__file__)), "platform": platform.platform(),
              "device": device, "chunks": [], "timestamp_kind": "source-audio segment boundaries; not word alignment"}
    _save(output, report)
    runtime_scope = ExitStack()
    try:
        artifact, artifact_sha = load_detector(detector_path)
        feature = artifact["feature"]
        from .model_variants import normalize_overrides, scoped_feature_models, helper_sha256
        overrides = normalize_overrides(artifact.get("feature_model_overrides", {}))
        if overrides and feature != "whisper":
            raise ValueError("Checkpoint overrides require a D11 Whisper feature artifact")
        runtime_scope.enter_context(scoped_feature_models(overrides, artifact["duration"]))
        pins, hypothesis, warnings = _pinning(artifact, feature, allow_unpinned)
        if artifact.get("feature_override_helper_sha256") and artifact["feature_override_helper_sha256"] != helper_sha256():
            warnings.append("Feature override helper differs from training provenance; compatibility unvalidated")
        report["warnings"] = warnings
        report["pinning"] = {"allow_unpinned": allow_unpinned, "feature_revisions": pins,
                             "hypothesis_policy": hypothesis, "feature_model_overrides": overrides,
                             "feature_override_helper_sha256": helper_sha256()}
        report["feature_runtime"] = {"versions": features._versions(),
                                     "implementation_sha256": _sha(Path(features.__file__))}
        if feature == "qwen_encoder":
            from .mlx_features import identity as qwen_identity
            current = qwen_identity(artifact["duration"], pins)  # Metadata only; no model load.
            report["feature_runtime"] = {"versions": current["versions"],
                "implementation_sha256": current["implementation_sha256"],
                "runtime_source_tree_sha256": current["runtime_source_tree_sha256"],
                "waveform_versions": current["waveform_versions"], "device": current["device"]}
        elif feature == "multi_encoder_qwen":
            from .extended_features import routing_provenance, runtime_provenance, validate_components
            if artifact.get("feature_routing") != routing_provenance(feature):
                raise ValueError("D38 artifact outer-router/estimator source differs from the current recipe")
            current_components = runtime_provenance(artifact["duration"], pins)
            stored = validate_components(artifact.get("feature_identities", []))
            actual = validate_components(current_components)
            if stored != actual:
                raise ValueError("D38 component model/runtime/source provenance differs from training")
            report["feature_runtime"].update(components=current_components,
                feature_routing=artifact["feature_routing"], devices=["cpu", "mlx-metal"])
        if artifact.get("feature_versions") and artifact["feature_versions"] != report["feature_runtime"]["versions"]:
            warnings.append("Feature package versions differ from training metadata; compatibility unvalidated")
        if artifact.get("feature_implementation_sha256") and artifact["feature_implementation_sha256"] != report["feature_runtime"]["implementation_sha256"]:
            warnings.append("Feature implementation differs from training metadata; compatibility unvalidated")
        duration = float(artifact["duration"])
        prefix_start, prefix_end, prefix = detection_window(audio_path, duration)
        prefix_rms = waveform_rms(prefix)
        record = {"id": "inference:" + report["input_audio_sha256"], "path": str(audio_path),
                  "duration": prefix_end-prefix_start, "start": prefix_start, "end": prefix_end}
        report["detector"] = {"artifact_sha256": artifact_sha, "training_code_commit": artifact["code_commit"],
                              "training_digest": artifact["training_digest"], "feature": feature,
                              "training_condition_seconds": duration, "detection_window": [prefix_start, prefix_end],
                              "window_selection": "first window above numerical-silence energy threshold; not speech VAD",
                              "supported_labels": list(artifact["labels"]), "classification_scope": "closed-set",
                              "coverage_note": "Scores assume one of the listed trained categories. Confidence and abstention do not establish coverage or reliable rejection of unseen Portuguese dialects."}
        report["stage"] = "detecting"
        if feature in {"text_char", "text_word", "acoustic_text"}:
            provisional = ASRAdapter(hypothesis["asr_name"], device=device, revision=hypothesis["revision"])
            try:
                record["asr_text"] = provisional.transcribe(prefix)
                report["detector"]["provisional_asr"] = provisional.identity
            finally:
                provisional.close()
        elif feature == "phone_ngram":
            provisional = PhoneAdapter(device=device, revision=hypothesis["revision"])
            try:
                record["phones"] = provisional.recognize(prefix)
                report["detector"]["provisional_phone_recognizer"] = provisional.identity
            finally:
                provisional.close()
        previous_pins = getattr(features, "MODEL_REVISIONS", None)
        features.MODEL_REVISIONS = dict(pins)
        try:
            matrix, ids = build_features([record], feature, cache_dir)
        finally:
            if previous_pins is None:
                del features.MODEL_REVISIONS
            else:
                features.MODEL_REVISIONS = previous_pins
        if ids != [record["id"]]:
            raise ValueError("Inference feature row misalignment")
        if artifact.get("feature_width") is not None and (matrix.ndim != 2 or matrix.shape[1] != artifact["feature_width"]):
            raise ValueError("Inference feature width differs from trained checkpoint variant")
        runtime_scope.close()
        probabilities, calibration = _probabilities(artifact, matrix)
        selected_threshold, threshold_status = _threshold(artifact, threshold)
        order = np.argsort(-probabilities)
        best = int(order[0])
        accepted = artifact["labels"][best] if probabilities[best] >= selected_threshold and prefix_rms > SILENCE_RMS_THRESHOLD else None
        report["detection"] = {"label": accepted, "decision": "accepted_closed_set_label" if accepted else "unknown_or_unsupported",
                               "ranked": [{"label": artifact["labels"][int(i)], "probability": float(probabilities[i])} for i in order],
                               "calibration": calibration, "threshold": selected_threshold, "threshold_status": threshold_status,
                               "coverage_labels": artifact["labels"], "open_set_guarantee": False,
                               "signal_quality": {"prefix_rms": prefix_rms, "silence_rms_threshold": SILENCE_RMS_THRESHOLD,
                                                  "numerical_silence": prefix_rms <= SILENCE_RMS_THRESHOLD},
                               "interpretation": "Only supplied artifact labels are modeled; confidence does not prove geographic origin or reject every unsupported dialect."}
        native_candidate = None
        if selected_policy is not None:
            from .pipeline_policy import select_asr
            native_candidate, prompt, policy = select_asr(selected_policy, accepted)
            chosen_asr = native_candidate['model']
            report['pipeline_policy'] = {'path': str(pipeline_policy), 'sha256': _sha(Path(pipeline_policy)),
                                         'verified_development_runs': selected_policy['_verified_development_runs']}
        else:
            chosen_asr, prompt, policy = _asr_policy(artifact, accepted, asr_name)
        report["conditioning"] = policy
        # Release the trained head before substantial downstream models load.
        del artifact["estimator"]
        del artifact, matrix
        gc.collect()
        report["stage"] = "transcribing_full_audio"
        _save(output, report)
        speech = None
        try:
            for start, end, samples in iter_audio_chunks(audio_path, 30):
                t = time.monotonic()
                silent = waveform_rms(samples) <= SILENCE_RMS_THRESHOLD
                if silent:
                    text = ""
                else:
                    if speech is None:
                        if native_candidate is not None:
                            from .selected_runtime import create_speech_adapter
                            speech = create_speech_adapter(native_candidate)
                        else:
                            speech = ASRAdapter(chosen_asr, device=device, revision=policy.get("model_revision"))
                        report["asr"] = {"name": chosen_asr, **speech.identity, "load_seconds": speech.load_seconds,
                                         "chunk_seconds": 30, "condition": "full audio in consecutive nonoverlapping chunks"}
                        t = time.monotonic()
                    text = speech.transcribe(samples, prompt=prompt)
                report["chunks"].append({"start": start, "end": end, "portuguese": text,
                                         "asr_skipped_numerical_silence": silent,
                                         "asr_seconds": time.monotonic() - t})
                if not silent and getattr(speech,'last_call_metadata',None) is not None:
                    report['chunks'][-1]['asr_runtime_metadata']=speech.last_call_metadata
                _save(output, report)
            if speech is None:
                report["asr"] = {"name": chosen_asr, "status": "not_loaded_all_chunks_numerically_silent"}
        finally:
            if speech is not None:
                speech.close()
        selected_english = selected_policy['english'] if selected_policy is not None else None
        if selected_english is not None and selected_english['type'] == 'direct_speech':
            from .native_adapters import create_native_adapter
            report['stage'] = 'direct_speech_translation'
            st = create_native_adapter(selected_english['candidate'])
            try:
                report['translation'] = {'type': 'direct_speech', **st.identity, 'load_seconds': st.load_seconds}
                for chunk, (start, end, samples) in zip(report['chunks'], iter_audio_chunks(audio_path, 30)):
                    t = time.monotonic()
                    chunk['english'] = '' if chunk['asr_skipped_numerical_silence'] else st.transcribe(samples)
                    chunk['translation_seconds'] = time.monotonic() - t
                    _save(output, report)
            finally:
                st.close()
        elif selected_english is not None and selected_english['type']=='mlx_text_mt':
            from .selected_runtime import create_selected_mt
            report['stage']='translating';_save(output,report)
            mt=create_selected_mt(selected_english)
            try:
                t=time.monotonic()
                translations=[];batches=[]
                texts=[chunk['portuguese'] for chunk in report['chunks']]
                for offset in range(0,len(texts),50):
                    source=texts[offset:offset+50]
                    batch=mt.translate_batch(source)
                    if len(batch['translations'])!=len(source):
                        raise ValueError('Selected text-MT output count differs from the full audio chunks')
                    translations.extend(batch['translations'])
                    batches.append({'offset':offset,'chunks':len(source),'metadata':batch['metadata']})
                report['translation']={'type':'mlx_text_mt',**mt.identity,
                    'batch_seconds':time.monotonic()-t,'batches':batches,
                    'timing_scope':'Serial batches of at most50 chunk texts, one model lifetime each; per-chunk time unmeasured'}
                for chunk,text in zip(report['chunks'],translations):
                    chunk['english']=text;chunk['translation_seconds']=None
                _save(output,report)
            finally:mt.close()
        elif translator or selected_english is not None:
            report["stage"] = "translating"
            mt_name = selected_english['name'] if selected_english is not None else translator
            mt_revision = selected_english['revision'] if selected_english is not None else None
            mt = TranslationAdapter(mt_name, device=device, revision=mt_revision)
            try:
                report["translation"] = {"name": mt_name, **mt.identity, "load_seconds": mt.load_seconds}
                for chunk in report["chunks"]:
                    t = time.monotonic()
                    chunk["english"] = mt.translate(chunk["portuguese"])
                    chunk["translation_seconds"] = time.monotonic() - t
                    _save(output, report)
            finally:
                mt.close()
        report.update(status="completed", stage="complete", audio_duration=report["chunks"][-1]["end"])
    except Exception as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
    finally:
        runtime_scope.close()
    report["wall_seconds"] = time.monotonic() - started
    _save(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audiofile", type=Path)
    parser.add_argument("--detector", required=True, type=Path, help="Trusted locally trained .joblib artifact")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--asr", choices=ASR_MODELS, default="whisper-small")
    parser.add_argument("--translator", choices=TRANSLATION_MODELS)
    parser.add_argument("--threshold", type=float, help="Override abstention threshold; explicitly unvalidated")
    parser.add_argument("--allow-unpinned", action="store_true", help="Explicitly allow unversioned detector dependencies with warnings")
    parser.add_argument('--pipeline-policy', type=Path, help='Frozen development-selected ASR and English translation configuration')
    args = parser.parse_args()
    output = args.output or Path(".artifacts/inference") / f"{args.audiofile.stem}-{uuid.uuid4().hex[:10]}.json"
    result = run(args.audiofile, args.detector, output, asr_name=args.asr,
                 translator=args.translator, threshold=args.threshold, allow_unpinned=args.allow_unpinned,
                 pipeline_policy=args.pipeline_policy)
    print(json.dumps({"status": result["status"], "output": str(output), "detection": result.get("detection"),
                      "error": result.get("error")}, indent=2))
    if result["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
