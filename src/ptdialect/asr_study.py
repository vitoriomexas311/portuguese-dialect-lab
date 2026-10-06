"""Reference-backed native ASR/ST studies with private predictions and public metrics."""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path
import time

import jiwer
import numpy as np

from .benchmark import balanced_subset, benchmark_identity, validate_isolation
from .cpp_runtime import transcribe_batch
from .downstream import TRANSLATION_MODELS, TranslationAdapter, normalize_transcript, score_predictions
from .io import digest, read_committed_json, read_jsonl, revision, utcnow, write_json, write_jsonl

PROMPTS = {"pt-BR": "Português brasileiro.", "pt-PT": "Português europeu."}


def frozen_runtime(selection, *, backend, model, task, translator, beam_size, limit_per_label):
    """Validate explicit test decoding/sampling and actual local runtime pins."""
    recipe = selection.get("test_recipe", {})
    expected = {"beam_size": beam_size, "maximum_per_label": limit_per_label,
                "minimum_clip_seconds": 3, "maximum_clip_seconds": 10}
    if any(recipe.get(k) != v for k, v in expected.items()):
        raise ValueError("Sealed study decoding or sampling differs from the frozen test recipe")
    key = f"{backend}:{model}"
    candidate = dict(selection.get("native_candidates", {}).get(key, {}))
    if (candidate.get("backend") != backend or candidate.get("model") != model
            or candidate.get("device") != "metal" or not candidate.get("pins")):
        raise ValueError("Sealed study requires an explicitly pinned native candidate")
    candidate["task"] = task
    if backend == "whisper.cpp":
        if candidate.get("beam_size") != beam_size:
            raise ValueError("Frozen candidate beam size differs from requested decoding")
    from .native_adapters import create_native_adapter
    adapter = create_native_adapter(candidate)
    try:
        identity = adapter.identity
        actual_build = {k: identity["runtime"][k] for k in ("binary_sha256", "library_sha256")}
        if selection.get("native_builds", {}).get(backend) != actual_build:
            raise ValueError("Sealed study native binary/library hashes differ from the frozen build")
    finally:
        adapter.close()
    mt_revision = None
    if translator:
        mt_revision = selection.get("translation_revisions", {}).get(TRANSLATION_MODELS[translator])
        if (not isinstance(mt_revision, str) or len(mt_revision) != 40
                or any(c not in "0123456789abcdef" for c in mt_revision)):
            raise ValueError("Sealed text translation requires a frozen immutable model revision")
    return identity, mt_revision


def study_identity(records):
    return digest({"benchmark": benchmark_identity(records),
                   "english_references": sorted((r["id"], digest(r.get("english")), r.get("english_provenance")) for r in records)})


def asr_metrics(rows):
    scored = [r for r in rows if r.get("task") == "transcribe" and r.get("reference_pt")]
    if not scored:
        return {"status": "unmeasured", "reason": "No aligned Portuguese reference transcripts"}
    by_speaker, by_label = collections.defaultdict(lambda: [0, 0]), collections.defaultdict(dict)
    edits = []
    for r in scored:
        ref, hyp = normalize_transcript(r["reference_pt"]), normalize_transcript(r["prediction"])
        out = jiwer.process_words(ref, hyp)
        errors = out.substitutions + out.deletions + out.insertions
        words = out.hits + out.substitutions + out.deletions
        if not words:
            continue
        by_speaker[(r["label"], r["speaker_id"])][0] += errors
        by_speaker[(r["label"], r["speaker_id"])][1] += words
        edits.append({"id_hash": digest(r["id"])[:20], "speaker_hash": digest(r["speaker_id"])[:20],
                      "label": r["label"], "substitutions": out.substitutions, "deletions": out.deletions,
                      "insertions": out.insertions, "reference_words": words,
                      "normalized_wer": errors / words})
    for (label, speaker), (errors, words) in by_speaker.items():
        by_label[label][speaker] = errors / words
    if not by_speaker:
        return {"status": "unmeasured", "reason": "Portuguese references contain no words after normalization",
                "reference_clips": len(scored)}
    per_label = {label: {"speaker_macro_normalized_wer": float(np.mean(list(values.values()))),
                         "speakers": len(values)} for label, values in by_label.items()}
    return {"status": "measured", "clips": len(scored), "speakers": len(by_speaker),
            "speaker_then_label_macro_normalized_wer": float(np.mean([v["speaker_macro_normalized_wer"] for v in per_label.values()])),
            "per_label": per_label, "edits": edits,
            "corpus": score_predictions(scored)["asr"],
            "interpretation": "Existing corpus transcripts; self-reported regional labels. WER can exceed 1 due to insertions."}


def _prompt_groups(records, condition, predictions, prompts):
    groups = collections.defaultdict(list)
    labels = sorted({r["label"] for r in records})
    if condition != "generic" and not prompts:
        raise ValueError("Conditioning requires an explicit documented prompt map")
    for r in records:
        label = None
        if condition == "oracle":
            label = r["label"]
        elif condition == "wrong":
            if len(labels) < 2:
                raise ValueError("Wrong-label control requires multiple labels")
            label = labels[(labels.index(r["label"]) + 1) % len(labels)]
        elif condition == "predicted":
            if r["id"] not in predictions:
                raise ValueError("Predicted condition is missing a detector prediction; oracle fallback is forbidden")
            label = predictions[r["id"]]
        elif condition != "generic":
            raise ValueError(condition)
        if label is not None and label not in prompts:
            if condition in {"oracle", "wrong"}:
                raise ValueError(f"No documented prompt for reference/control label {label}")
            label = None  # Unsupported prediction explicitly falls back to generic ASR.
        groups[prompts.get(label)].append(r)
    return groups


def run(manifest, *, model="small", split="dev", condition="generic", task="transcribe",
        translator=None, prompt_file=None, prediction_file=None, limit_per_label=50,
        output_root=".artifacts/asr-studies", evidence_root="results/asr",
        selection_file="results/pipeline-selection.json", beam_size=5, backend="whisper.cpp",
        translator_revision=None):
    if translator_revision is not None:
        if not translator or not isinstance(translator_revision, str) or not re.fullmatch(r"[0-9a-f]{40}", translator_revision):
            raise ValueError("A translator revision requires a translator and an immutable full 40-character SHA")
    records = read_jsonl(manifest)
    validate_isolation(records)
    frozen_identity, mt_revision = None, None
    if split == "test":
        selection_path = Path(selection_file)
        if not selection_path.exists():
            raise ValueError("Sealed study evaluation requires a committed frozen pipeline selection")
        selection = read_committed_json(selection_path)
        recipe = {"model": model, "task": task, "condition": condition, "translator": translator, "backend": backend}
        if selection.get("frozen") is not True or recipe not in selection.get("allowed_native_runs", []):
            raise ValueError("Requested sealed-test recipe is outside the frozen selection")
        if selection.get("benchmark_identity") != benchmark_identity(records):
            raise ValueError("Sealed study manifest differs from the recorded selection")
        if selection.get("study_identity") != study_identity(records):
            raise ValueError("Sealed study English references or provenance differ from the selection")
        frozen_identity, mt_revision = frozen_runtime(selection, backend=backend, model=model, task=task,
                          translator=translator, beam_size=beam_size, limit_per_label=limit_per_label)
        if translator_revision is not None and translator_revision != mt_revision:
            raise ValueError("Requested translator revision differs from the frozen sealed-test revision")
    else:
        mt_revision = translator_revision
    chosen = balanced_subset([r for r in records if r["split"] == split and 3 <= r["duration"] <= 10], limit_per_label)
    if not chosen:
        raise ValueError("No aligned 3–10 second clips in selected partition")
    if translator and task != "transcribe":
        raise ValueError("Do not translate already-English direct speech translation output")
    if backend not in {"whisper.cpp", "nemo"}:
        raise ValueError("Unsupported native ASR backend")
    if backend == "nemo" and (task != "transcribe" or condition != "generic" or model != "parakeet"):
        raise ValueError("Parakeet native baseline requires model=parakeet, generic transcription; no direct translation or prompt API")
    prompts = json.loads(Path(prompt_file).read_text()) if prompt_file else PROMPTS
    predictions = json.loads(Path(prediction_file).read_text()) if prediction_file else {}
    if split == "test" and condition != "generic" and selection.get("conditioning_prompt_digest") != digest(prompts):
        raise ValueError("Sealed conditioning prompt map differs from the frozen policy")
    groups = _prompt_groups(chosen, condition, predictions, prompts)
    stamp = utcnow().replace(":", "").replace("-", "").replace(".", "")
    run_id = f"native-{model}-{task}-{translator or 'none'}-{condition}-{split}-{stamp}"
    directory = Path(output_root) / run_id
    directory.mkdir(parents=True)
    rows, native_reports = [], []
    started = time.monotonic()
    result = {"run_id": run_id, "status": "running", "code_commit": revision(), "created_at": utcnow(),
              "model": model, "backend": backend + "/metal", "task": task, "translator": translator,
              "translator_revision_requested": translator_revision,
              "condition": condition, "split": split, "benchmark_identity": benchmark_identity(records),
              "study_identity": study_identity(records),
              "evaluation_digest": digest([r["id"] for r in chosen]), "clips": len(chosen),
              "beam_size": beam_size if backend == "whisper.cpp" else None, "private_output": str(directory),
              "maximum_per_label": limit_per_label, "clip_duration_range_seconds": [3, 10],
              "frozen_runtime_validation": frozen_identity,
              "prompt_map_digest": digest(prompts) if condition != "generic" else None,
              "detector_prediction_map_digest": digest(predictions) if condition == "predicted" else None,
              "label_levels": sorted({r.get("label_level", "unspecified") for r in chosen})}
    public_path = Path(evidence_root) / f"{run_id}.json"
    write_json(public_path, result)
    try:
        for number, (prompt, group) in enumerate(groups.items()):
            if backend == "nemo":
                from .nemo_runtime import transcribe_batch as nemo_transcribe
                native = nemo_transcribe([r["path"] for r in group], directory / f"batch-{number}",
                                         device="metal", timeout_seconds=3600)
            else:
                native = transcribe_batch([r["path"] for r in group], directory / f"batch-{number}",
                                          model_name=model, device="metal", task=task, prompt=prompt,
                                          beam_size=beam_size, timeout_seconds=3600)
            native_reports.append({k: v for k, v in native.items() if k not in {"predictions", "files"}})
            if native["status"] != "completed":
                raise RuntimeError(f"Native ASR batch failed: {native.get('error')}")
            if native.get("metal_acceleration_claim") is not True:
                raise RuntimeError("Native Metal execution was not verified; CPU/backend fallback is forbidden")
            if len(native["predictions"]) != len(group):
                raise ValueError("Native prediction count mismatch")
            for r, prediction in zip(group, native["predictions"]):
                row = {"id": r["id"], "speaker_id": r["speaker_id"], "label": r["label"],
                       "task": task, "prediction": prediction["text"], "reference_pt": r.get("text"),
                       "reference_en": r.get("english"), "english_provenance": r.get("english_provenance"),
                       "audio_seconds": r["duration"], "prompt": prompt}
                if task == "translate":
                    row["translation"] = row["prediction"]
                rows.append(row)
        mt_identity = None
        if translator:
            mt = TranslationAdapter(translator, device="cpu", revision=mt_revision)
            mt_identity = mt.identity
            result.update(translation_identity=mt_identity, translator_revision_actual=mt_identity.get("revision"))
            try:
                if mt_revision is not None and mt_identity.get("revision") != mt_revision:
                    raise ValueError("Actual text translator revision differs from the requested/frozen revision")
                for row in rows:
                    row["translation"] = mt.translate(row["prediction"])
            finally:
                mt.close()
        write_jsonl(directory / "predictions.jsonl", rows)
        human_english = all(r.get("english_provenance") and r.get("reference_en") for r in rows)
        result.update(status="completed", native=native_reports, translation_identity=mt_identity,
                      translator_revision_actual=mt_identity.get("revision") if mt_identity else None,
                      asr_metrics=asr_metrics(rows),
                      translation_metrics=score_predictions(rows, english_references_human=human_english)["translation"],
                      human_english_provenance_enabled=human_english,
                      inference_audio_seconds=sum(r["duration"] for r in chosen),
                      native_subprocess_seconds=sum(r["subprocess_wall_seconds"] for r in native_reports))
    except Exception as exc:
        result.update(status="failed", native=native_reports, error_type=type(exc).__name__, error=str(exc))
    result["wall_seconds"] = time.monotonic() - started
    write_json(public_path, result)
    print(json.dumps({k: result[k] for k in ("run_id", "status", "asr_metrics", "translation_metrics", "error") if k in result}, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--model", default="small")
    parser.add_argument("--backend", choices=("whisper.cpp", "nemo"), default="whisper.cpp")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--condition", choices=("generic", "oracle", "predicted", "wrong"), default="generic")
    parser.add_argument("--task", choices=("transcribe", "translate"), default="transcribe")
    parser.add_argument("--translator", choices=("opusmt",))
    parser.add_argument("--translator-revision", help="Immutable translator commit SHA; must match the frozen pin on sealed test")
    parser.add_argument("--prompt-file")
    parser.add_argument("--prediction-file")
    parser.add_argument("--limit-per-label", type=int, default=50)
    parser.add_argument("--selection-file", default="results/pipeline-selection.json")
    parser.add_argument("--beam-size", type=int, default=5)
    args = vars(parser.parse_args())
    result = run(**args)
    if result["status"] != "completed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
