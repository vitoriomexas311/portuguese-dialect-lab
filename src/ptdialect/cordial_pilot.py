"""Private, unvalidated CORDIAL feasibility pilot; no detector/ASR quality claim.

The prepare/model-stage commands never import or run a speech model. Alignment
requires a later explicit coordinator allocation and a separate command flag.
All full transcripts, source account keys, recording IDs and audio stay local.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import re
from pathlib import Path
import unicodedata
import urllib.request
import time
import sys
import resource
import xml.etree.ElementTree as ET
import zipfile

from ptdialect.data import ByteBudget, download

NORTH = {"CTL", "FIS", "GIA", "LAR", "MIN", "MST", "OUT", "PFT", "STA", "VPA"}
SOUTH = {"AAL", "AJT", "ALC", "ALV", "CBV", "CPT", "EXB", "LUZ", "LVR", "MLD", "MTM", "MTV", "PAL", "SRP", "STJ"}
AUDIO_BASE = "https://corpora.ugr.es/synapse/"
MODEL = "jonatasgrosman/wav2vec2-large-xlsr-53-portuguese"
MODEL_REVISION = "634ac655299bcdc46c83bc01da9bab52d2987e4f"
SEED = 42
PROTOCOL = "cordial-private-pilot-v1"


def _sha(value: bytes | str) -> str:
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    part.replace(path)


def _order(value: str) -> str:
    return _sha(f"{SEED}:{value}")


def _time_seconds(text: str) -> float:
    parts = [float(p.replace(",", ".")) for p in text.strip().split(":")]
    if len(parts) not in {2, 3}:
        raise ValueError("Expected source minute/second or hour/minute/second notation")
    return sum(value * 60 ** power for power, value in enumerate(reversed(parts)))


def _interval_seconds(reference: str) -> float | None:
    match = re.search(r"\bIntervalo\s+([0-9]+(?::[0-9]+){1,2}(?:[.,][0-9]+)?)\s*[-–]\s*([0-9]+(?::[0-9]+){1,2}(?:[.,][0-9]+)?)", reference, re.I)
    if not match:
        return None
    seconds = _time_seconds(match.group(2)) - _time_seconds(match.group(1))
    return seconds if seconds > 0 else None


def _surface_tokens(element: ET.Element) -> list[dict]:
    """Use original parent-token surfaces; never duplicate analytic dtok parts."""
    output = []
    def visit(node):
        if node.tag in {"vocal", "pause", "gap", "desc"}:
            return
        if node.tag == "tok":
            text = (node.text or "").strip()
            if text:
                output.append({"source_token_id": node.get("id"), "surface": text})
            return
        for child in node:
            visit(child)
    visit(element)
    if output and re.fullmatch(r"(?:INF|INQ)[0-9]*[:.]?", output[0]["surface"]):
        output.pop(0)
    return output


def _normalization(surface: str) -> str:
    text = unicodedata.normalize("NFC", surface).lower()
    # Mechanical punctuation handling only. Digits and unsupported letters are
    # preserved for explicit rejection, never expanded using generated ASR text.
    return " ".join("".join(" " if unicodedata.category(c).startswith("P") else c for c in text).split())


def _turn_flags(element: ET.Element) -> list[str]:
    flags = set()
    for node in element.iter():
        if node.tag == "seg" and node.get("type") in {"overlap_beg", "overlap_end"}:
            flags.add("overlap")
        if node.tag in {"gap", "supplied"}:
            flags.add("uncertain_or_reconstructed")
        if node.get("reason") in {"inaudible", "broken"}:
            flags.add(node.get("reason"))
    return sorted(flags)


def parse_source(xml_zip: Path) -> tuple[list[dict], dict]:
    records = []
    totals = Counter()
    with zipfile.ZipFile(xml_zip) as archive:
        for filename in sorted(archive.namelist()):
            if not filename.endswith(".xml"):
                continue
            totals["xml_files"] += 1
            try:
                root = ET.fromstring(archive.read(filename))
            except ET.ParseError:
                totals["malformed_xml_excluded"] += 1
                continue
            code = root.findtext('.//setting/name[@type="place_code"]')
            if code not in NORTH | SOUTH:
                totals["outside_conservative_mainland_core"] += 1
                continue
            if not any(node.get("corresp") == "syn_odd.xml#ALEPG" for node in root.findall(".//sourceDesc")):
                totals["other_original_projects_excluded"] += 1
                continue
            original_reference = root.findtext(".//biblFull/sourceDesc/recordingStmt/recording/ab") or ""
            if "intervalo" not in original_reference.lower():
                totals["missing_recording_interval_excluded"] += 1
                continue
            track_reference = re.split(r"\bIntervalo\b", original_reference, flags=re.I)[0]
            track_key = "cordial-track:" + _sha(code + ":" + " ".join(track_reference.casefold().split()))
            people = {node.get("id") for node in root.findall('.//person[@role="informant"]') if node.get("id")}
            person_keys = {person: "cordial-informant:" + _sha(code + ":" + person) for person in people}
            urls = [node.get("url") for node in root.findall(".//media") if node.get("url", "").startswith("Audio/")]
            if len(urls) != 1:
                totals["missing_or_ambiguous_media_excluded"] += 1
                continue
            turns = []
            for position, utterance in enumerate(root.findall(".//text/body//u")):
                who = utterance.get("who", "")
                role = "informant" if who in people else ("interviewer" if who.startswith("INQ") else "unresolved")
                tokens = _surface_tokens(utterance)
                original_text = " ".join(token["surface"] for token in tokens)
                normalized = _normalization(original_text)
                lexical_words = re.findall(r"[^\W\d_]+", normalized, flags=re.UNICODE)
                flags = _turn_flags(utterance)
                turns.append({"position": position, "source_utterance_id": utterance.get("id"),
                    "role": role, "informant_key": person_keys.get(who),
                    "source_who": who, "original_text": original_text,
                    "alignment_text": normalized, "source_tokens": tokens,
                    "lexical_word_count": len(lexical_words), "flags": flags,
                    "eligible_informant_target": role == "informant" and len(lexical_words) >= 12 and not flags})
            records.append({"source_excerpt_id": Path(filename).stem,
                "locality": code, "group": "pt-PT-cintra-northern" if code in NORTH else "pt-PT-cintra-central-southern",
                "mapping_provenance": "Conservative original Cintra1971 text/Map2 crosswalk; docs/data/CORDIAL_ALIGNMENT_PLAN.md",
                "source_project": "ALEPG", "source_track_key": track_key,
                "source_recording_reference": original_reference,
                "informant_keys": sorted(person_keys.values()),
                "audio_url": AUDIO_BASE + urls[0], "source_interval_estimate_seconds": _interval_seconds(original_reference),
                "license": "CC-BY-NC-ND-4.0; private noncommercial research adaptation only",
                "native_provenance": "Project traditional locally raised/resident dialect-informant sampling; role annotation is not independent L1/identity verification",
                "turns": turns,
                "source_flags": _turn_flags(root.find(".//text/body")),
                "source_xml_sha256": _sha(archive.read(filename))})
    # Union all aliases sharing an excerpt or original recording track BEFORE
    # selecting clean excerpts; selecting first would miss cross-excerpt links.
    parent = {key: key for record in records for key in record["informant_keys"] + [record["source_track_key"]]}
    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]; key = parent[key]
        return key
    for record in records:
        keys = record["informant_keys"] + [record["source_track_key"]]
        for key in keys[1:]:
            parent[find(key)] = find(keys[0])
    members = defaultdict(list)
    for key in parent:
        members[find(key)].append(key)
    component_ids = {representative: "cordial-component:" + _sha("|".join(sorted(keys)))
                     for representative, keys in members.items()}
    for record in records:
        record["participant_track_component"] = component_ids[find(record["source_track_key"])]
    totals["mainland_ALEPG_records"] = len(records)
    return records, dict(totals)


def select_pilot(records: list[dict]) -> tuple[list[dict], dict]:
    eligible = []
    for record in records:
        if record["source_flags"] or any(turn["role"] == "unresolved" for turn in record["turns"]):
            continue
        if not any(turn["eligible_informant_target"] for turn in record["turns"]):
            continue
        seconds = record["source_interval_estimate_seconds"]
        if seconds is None or seconds > 240:
            continue
        if any(any(char.isdigit() for char in turn["alignment_text"]) for turn in record["turns"]):
            continue
        eligible.append(record)
    grouped = defaultdict(list)
    for record in eligible:
        grouped[record["group"]].append(record)
    pairs = {}
    for group in ["pt-PT-cintra-northern", "pt-PT-cintra-central-southern"]:
        options = []
        for a, b in itertools.combinations(grouped[group], 2):
            if a["participant_track_component"] == b["participant_track_component"] or a["locality"] == b["locality"]:
                continue
            options.append((a, b))
        if not options:
            raise ValueError(f"No two eligible distinct locality/component excerpts for {group}")
        options.sort(key=lambda pair: (sum(r["source_interval_estimate_seconds"] for r in pair), _order("|".join(sorted(r["source_excerpt_id"] for r in pair)))))
        pairs[group] = options[0]
    selected = [record for group in sorted(pairs) for record in pairs[group]]
    if len({r["participant_track_component"] for r in selected}) != 4:
        raise ValueError("Selected participant/track groups are not all distinct")
    return selected, {"eligible_clean_excerpts": len(eligible),
                      "eligible_by_group": dict(Counter(r["group"] for r in eligible)),
                      "selection": "Two distinct localities/components per class; minimize source-interval estimate, seed42 hash tie-break; no model scores used."}


def prepare(xml_zip: Path, output_dir: Path) -> dict:
    """Download at most four original MP3s, never a model or an alignment job."""
    import soundfile as sf
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    source_before = _sha(xml_zip.read_bytes())
    records, source_counts = parse_source(xml_zip)
    selected, selection = select_pilot(records)
    # 50 decimal MB bound includes previously staged source audio in this pilot.
    audio_dir = output_dir / "audio"
    budget = ByteBudget(50_000_000, sum(p.stat().st_size for p in audio_dir.glob("*.mp3")))
    prepared = []
    for record in selected:
        destination = audio_dir / (record["source_excerpt_id"] + ".mp3")
        provenance = download(record["audio_url"], destination, 50_000_000, budget)
        header = sf.info(str(destination))
        if header.duration <= 0 or header.channels < 1:
            raise ValueError("Original pilot audio has an invalid header; preserve and review")
        item = dict(record)
        item.update({"audio_path": str(destination), "audio_sha256": provenance["sha256"],
                     "audio_bytes": provenance["bytes"], "actual_duration": header.duration,
                     "sample_rate": header.samplerate, "channels": header.channels,
                     "audio_format": header.format})
        prepared.append(item)
    if _sha(xml_zip.read_bytes()) != source_before:
        raise ValueError("Original XML source changed")
    local = {"protocol": PROTOCOL, "status": "audio_and_reference_prepared_alignment_not_run",
             "source_xml_zip": str(xml_zip.resolve()), "source_xml_zip_sha256": source_before,
             "source_counts": source_counts, "selection": selection, "excerpts": prepared,
             "human_boundary_role_qc": "not_performed", "primary_data": "blocked_pending_alignment_and_human_QC"}
    _write(output_dir / "pilot.local.json", local)
    summary = {"protocol": PROTOCOL, "status": local["status"], "excerpts": len(prepared),
        "groups": dict(Counter(r["group"] for r in prepared)),
        "distinct_components": len({r["participant_track_component"] for r in prepared}),
        "distinct_localities": len({r["locality"] for r in prepared}),
        "source_interval_estimated_seconds": sum(r["source_interval_estimate_seconds"] for r in prepared),
        "actual_audio_seconds": sum(r["actual_duration"] for r in prepared),
        "audio_bytes": sum(r["audio_bytes"] for r in prepared),
        "original_channel_counts": dict(Counter(str(r["channels"]) for r in prepared)),
        "eligible_informant_turns": sum(t["eligible_informant_target"] for r in prepared for t in r["turns"]),
        "alignment_reference_turn_counts": dict(Counter(t["role"] for r in prepared for t in r["turns"])),
        "selection_metadata_counts": selection, "xml_unchanged": True,
        "audio_header_errors": 0, "alignment_run": False,
        "human_boundary_role_qc": "not_performed", "primary_data": local["primary_data"]}
    _write(output_dir / "acquisition-summary.local.json", summary)
    return summary


def stage_model(model_dir: Path) -> dict:
    """Stage pinned public files only; never instantiate or run the model."""
    model_dir = model_dir.resolve(); model_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/api/models/{MODEL}/tree/{MODEL_REVISION}?limit=1000"
    listing = json.load(urllib.request.urlopen(url, timeout=30))
    entries = {entry["path"]: entry for entry in listing if entry["type"] == "file"}
    names = [name for name in ["config.json", "vocab.json", "preprocessor_config.json", "tokenizer_config.json", "special_tokens_map.json", "README.md", "pytorch_model.bin"] if name in entries]
    if "pytorch_model.bin" not in names:
        raise ValueError("Pinned expected weight file is missing; do not substitute a model")
    expected_size = sum(entries[name]["size"] for name in names)
    if expected_size > 1_300_000_000:
        raise ValueError("Pinned model staging exceeds the 1.3GB allocation")
    budget = ByteBudget(1_300_000_000, sum(p.stat().st_size for p in model_dir.iterdir() if p.is_file()))
    reports = []
    for name in names:
        provenance = download(f"https://huggingface.co/{MODEL}/resolve/{MODEL_REVISION}/{name}", model_dir / name, 1_300_000_000, budget)
        expected = entries[name].get("lfs", {}).get("oid")
        if expected and provenance["sha256"] != expected:
            raise ValueError("Staged model object hash differs from pinned Git LFS object")
        reports.append({"file": name, **provenance, "matches_pinned_lfs": bool(expected)})
    result = {"model": MODEL, "revision": MODEL_REVISION, "license": "Apache-2.0 per model card",
              "status": "files_staged_no_model_loaded_or_run", "bytes": sum(r["bytes"] for r in reports),
              "files": reports, "inference_run": False}
    _write(model_dir / "staging.local.json", result)
    return result




def validate_reference(pilot: Path, model_dir: Path) -> dict:
    """Literal vocabulary check only; no model import, load, or inference."""
    local = json.loads(pilot.read_text())
    vocabulary = json.loads((model_dir / "vocab.json").read_text())
    unknown = Counter()
    turn_count = Counter()
    word_count = Counter()
    for excerpt in local["excerpts"]:
        for turn in excerpt["turns"]:
            turn_count[turn["role"]] += 1
            word_count[turn["role"]] += turn["lexical_word_count"]
            for character in turn["alignment_text"]:
                if character != " " and character not in vocabulary:
                    unknown[character] += 1
    report = {"status": "literal_ctc_reference_checked_no_inference",
              "reference_turn_counts": dict(turn_count), "lexical_word_counts": dict(word_count),
              "unknown_character_occurrences": sum(unknown.values()),
              "unknown_character_types": len(unknown),
              "interviewer_reference_preserved": turn_count["interviewer"] > 0,
              "model_loaded": False, "model_inference": False}
    _write(pilot.parent / "reference-check.local.json", {**report, "unknown_characters": dict(unknown)})
    return report


def _literal_ctc_tokens(text: str, vocabulary: dict) -> list[int]:
    if "|" not in vocabulary:
        raise ValueError("Pinned expected word-boundary symbol missing")
    unknown = {character for character in text if character != " " and character not in vocabulary}
    if unknown:
        raise ValueError("Reference has unsupported characters; do not invent text or delete an interviewer turn")
    return [vocabulary["|"] if character == " " else vocabulary[character] for character in text]


def _bounded_emissions(audio, model, feature_extractor, torch, np, deadline=None):
    """CTC logits with an explicitly checked, contiguous global frame grid."""
    sr = 16000
    receptive_field, stride = 1, 1
    for kernel, step in zip(model.config.conv_kernel, model.config.conv_stride):
        receptive_field += (kernel - 1) * stride
        stride *= step
    window, overlap = 20 * sr, sr
    step_samples = window - overlap
    if any(value % stride for value in [window, overlap, step_samples]):
        raise ValueError("Window settings do not match the CTC frame grid")
    expected_frames = (len(audio) - receptive_field) // stride + 1
    if expected_frames < 1:
        raise ValueError("Audio shorter than acoustic receptive field")
    starts = list(range(0, len(audio), step_samples))
    rows, global_indices = [], []
    half_overlap_frames = overlap // stride // 2
    for position, start in enumerate(starts):
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("Allocated pilot wall-time budget exhausted between CTC windows")
        window_audio = audio[start:start + window]
        if len(window_audio) < receptive_field:
            continue
        left = 0 if position == 0 else start // stride + half_overlap_frames
        right = expected_frames if position == len(starts) - 1 else starts[position + 1] // stride + half_overlap_frames
        if left >= expected_frames:
            continue
        inputs = feature_extractor(window_audio, sampling_rate=sr, return_tensors="pt", return_attention_mask=True)
        with torch.inference_mode():
            output = model(**inputs).logits[0].log_softmax(-1).cpu().numpy()
        indices = np.arange(len(output), dtype=np.int64) + start // stride
        keep = (indices >= left) & (indices < right) & (indices < expected_frames)
        rows.append(output[keep]); global_indices.append(indices[keep])
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_bytes = rss if sys.platform == "darwin" else rss * 1024
        if rss_bytes > 8 * 1024 ** 3:
            raise MemoryError("Pilot exceeded its 8GiB observed-process RSS ceiling")
    indices = np.concatenate(global_indices)
    if not np.array_equal(indices, np.arange(expected_frames)):
        raise ValueError("Chunk stitching has missing/duplicate global CTC frames")
    return np.concatenate(rows), stride / sr, receptive_field / (2 * sr)


def synthetic_api_control(output_dir: Path) -> dict:
    """Test alignment API using constructed arrays only; no audio/model input."""
    from importlib.metadata import version
    if version("ctc-segmentation") != "1.7.5":
        raise ValueError("Synthetic control requires ctc-segmentation==1.7.5")
    import numpy as np
    import ctc_segmentation as ctc
    before_models = {name for name in sys.modules if name in {"torch", "transformers"}}
    if before_models:
        raise ValueError("Run the synthetic-only control in a fresh process without speech models")
    # A synthetic 16-symbol vocabulary and two two-token utterances. This is a
    # mathematical API fixture, not a speech sample or natural-language label.
    frame_labels = np.concatenate([np.full(count, label, dtype=np.int64) for label, count in
                                   [(0, 8), (1, 12), (0, 6), (2, 12), (0, 12),
                                    (3, 12), (0, 6), (4, 12), (0, 36)]])
    probabilities = np.full((len(frame_labels), 16), 0.001, dtype=np.float32)
    probabilities[np.arange(len(frame_labels)), frame_labels] = 0.985
    cases = {"constructed_high_signal": np.log(probabilities),
             "constructed_uniform_low_signal": np.full_like(probabilities, -np.log(16.0))}
    observations = {}
    for name, emissions in cases.items():
        settings = ctc.CtcSegmentationParameters()
        settings.char_list = [str(index) for index in range(16)]
        settings.blank = 0
        settings.index_duration = 0.02
        sequences = [np.array([1, 2], dtype=np.int64), np.array([3, 4], dtype=np.int64)]
        targets, begins = ctc.prepare_token_list(settings, sequences)
        timings, char_probs, states = ctc.ctc_segmentation(settings, emissions, targets)
        segments = ctc.determine_utterance_segments(settings, begins, char_probs, timings,
                                                   ["synthetic_sequence_1", "synthetic_sequence_2"])
        assert len(segments) == 2 and all(len(segment) == 3 for segment in segments)
        rows = np.asarray(segments, dtype=float)
        assert np.isfinite(rows).all() and (rows[:, 1] >= rows[:, 0]).all()
        assert (rows[:, 0] >= 0).all() and (rows[:, 1] <= len(frame_labels) * 0.02).all()
        scores = rows[:, 2]
        observations[name] = {"segments": len(segments), "return_shape": list(rows.shape),
            "finite_in_range": True,
            "log_confidence_percentiles": {str(p): float(np.percentile(scores, p)) for p in [5, 50, 95]},
            "accepted_at_unvalidated_minus2_gate": int((scores >= -2.0).sum()),
            "rejected_at_unvalidated_minus2_gate": int((scores < -2.0).sum())}
    assert observations["constructed_high_signal"]["accepted_at_unvalidated_minus2_gate"] == 2
    assert observations["constructed_uniform_low_signal"]["rejected_at_unvalidated_minus2_gate"] == 2
    assert not {"torch", "transformers"}.intersection(sys.modules)
    report = {"status": "synthetic_alignment_API_control_completed",
              "ctc_segmentation_version": version("ctc-segmentation"), "cases": observations,
              "natural_audio_read": False, "speech_model_imported": False,
              "speech_model_inference": False, "confidence_threshold_validated_on_speech": False,
              "ASR_accuracy_evaluation": False, "dialect_detection_evaluation": False}
    _write(output_dir / "synthetic-api-control.local.json", report)
    return report


def align_allocated(pilot: Path, model_dir: Path, output_dir: Path,
                    allocation_tag: str, allocated_run: bool = False,
                    min_log_confidence: float = -2.0, inward_margin: float = 0.25,
                    maximum_wall_seconds: float = 1200.0) -> dict:
    """Emit PRIVATE candidate intervals only after separate root allocation.

    This uses supplied text for forced alignment. It never scores a recognizer,
    trains a dialect model, exports a primary manifest, or claims human QC.
    """
    if not allocated_run or not allocation_tag.strip():
        raise ValueError("Separate coordinator model allocation and --allocated-run are required")
    from importlib.metadata import version
    if version("ctc-segmentation") != "1.7.5":
        raise ValueError("Prototype requires the separately staged ctc-segmentation==1.7.5")
    import numpy as np
    import scipy.signal
    import soundfile as sf
    import torch
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    import ctc_segmentation as ctc
    import math

    pilot = pilot.resolve(); model_dir = model_dir.resolve(); output_dir = output_dir.resolve()
    if output_dir == pilot.parent or output_dir == model_dir:
        raise ValueError("Alignment output must be separate from source/model directories")
    local = json.loads(pilot.read_text())
    staging = json.loads((model_dir / "staging.local.json").read_text())
    if staging["model"] != MODEL or staging["revision"] != MODEL_REVISION:
        raise ValueError("Staged model does not match the pinned checkpoint")
    # Verify metadata as well as weights: changed vocabulary/configuration must
    # not silently redefine the pinned model or supplied reference encoding.
    for item in staging["files"]:
        digest = hashlib.sha256()
        with (model_dir / item["file"]).open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != item["sha256"]:
            raise ValueError("A staged checkpoint file changed before model load")
    reference_check = validate_reference(pilot, model_dir)
    if reference_check["unknown_character_occurrences"]:
        raise ValueError("Unsupported literal reference symbols require explicit source review")
    vocabulary = json.loads((model_dir / "vocab.json").read_text())
    start_time = time.monotonic()
    torch.set_num_threads(4)
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_dir, local_files_only=True)
    model = Wav2Vec2ForCTC.from_pretrained(model_dir, local_files_only=True,
                                         torch_dtype=torch.float32, trust_remote_code=False).to("cpu").eval()
    if model.config.pad_token_id is None:
        raise ValueError("Pinned CTC blank token is unspecified")
    all_intervals, accepted, rejected = [], [], Counter()
    processed_seconds = 0.0
    for excerpt in local["excerpts"]:
        if time.monotonic() - start_time > maximum_wall_seconds:
            raise TimeoutError("Allocated pilot wall-time budget exhausted between excerpts")
        if _sha(Path(excerpt["audio_path"]).read_bytes()) != excerpt["audio_sha256"]:
            raise ValueError("Original source audio changed before alignment")
        audio, rate = sf.read(excerpt["audio_path"], dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if rate != 16000:
            divisor = math.gcd(rate, 16000)
            audio = scipy.signal.resample_poly(audio, 16000 // divisor, rate // divisor).astype(np.float32)
        duration = len(audio) / 16000
        reference_turns = [turn for turn in excerpt["turns"] if turn["alignment_text"]]
        sequences = [np.array(_literal_ctc_tokens(turn["alignment_text"], vocabulary), dtype=np.int64) for turn in reference_turns]
        emissions, index_duration, time_offset = _bounded_emissions(
            audio, model, feature_extractor, torch, np,
            deadline=start_time + maximum_wall_seconds)
        settings = ctc.CtcSegmentationParameters()
        settings.char_list = [next(key for key, value in vocabulary.items() if value == index) for index in range(len(vocabulary))]
        settings.blank = model.config.pad_token_id
        settings.index_duration = index_duration
        targets, begins = ctc.prepare_token_list(settings, sequences)
        timings, char_probs, states = ctc.ctc_segmentation(settings, emissions, targets)
        segments = ctc.determine_utterance_segments(settings, begins, char_probs, timings,
                                                   [turn["alignment_text"] for turn in reference_turns])
        indexed = {}
        for turn, (begin, end, score) in zip(reference_turns, segments):
            row = {"source_excerpt_id": excerpt["source_excerpt_id"], "source_utterance_id": turn["source_utterance_id"],
                   "position": turn["position"], "role": turn["role"], "begin": float(begin + time_offset),
                   "end": float(end + time_offset), "log_confidence": float(score),
                   "reference_text": turn["original_text"], "source_tokens": turn["source_tokens"]}
            indexed[turn["position"]] = row; all_intervals.append(row)
        for turn in excerpt["turns"]:
            if not turn["eligible_informant_target"]:
                continue
            aligned = indexed.get(turn["position"])
            reason = None
            if aligned is None:
                reason = "missing_alignment"
            elif not all(math.isfinite(aligned[key]) for key in ["begin", "end", "log_confidence"]):
                reason = "nonfinite_alignment"
            elif aligned["begin"] < 0 or aligned["end"] > duration or aligned["end"] <= aligned["begin"]:
                reason = "invalid_or_outside_audio_boundary"
            elif aligned["log_confidence"] < min_log_confidence:
                reason = "below_unvalidated_log_confidence_threshold"
            elif turn["flags"]:
                reason = "uncertain_or_overlap_source_turn"
            else:
                for neighbor in [turn["position"] - 1, turn["position"] + 1]:
                    if 0 <= neighbor < len(excerpt["turns"]) and (neighbor not in indexed or excerpt["turns"][neighbor]["flags"]):
                        reason = "uncertain_neighbor_boundary"
                    elif neighbor in indexed:
                        other = indexed[neighbor]
                        if not all(math.isfinite(other[key]) for key in ["begin", "end", "log_confidence"]):
                            reason = "nonfinite_neighbor_alignment"
                        elif ((neighbor < turn["position"] and other["end"] > aligned["begin"])
                              or (neighbor > turn["position"] and other["begin"] < aligned["end"])):
                            reason = "overlapping_aligned_neighbor_boundary"
            if reason:
                rejected[reason] += 1; continue
            begin, end = aligned["begin"] + inward_margin, aligned["end"] - inward_margin
            end = min(end, begin + 10.0)
            if end - begin < 3.0:
                rejected["short_after_inward_margin"] += 1; continue
            accepted.append({"source_audio": excerpt["audio_path"], "source_audio_sha256": excerpt["audio_sha256"],
                "source_excerpt_id": excerpt["source_excerpt_id"], "source_utterance_id": turn["source_utterance_id"],
                "source_track_key": excerpt["source_track_key"], "informant_key": turn["informant_key"],
                "participant_track_component": excerpt["participant_track_component"],
                "group": excerpt["group"], "role": "informant", "begin": begin, "end": end,
                "log_confidence": aligned["log_confidence"], "inward_margin": inward_margin,
                "text": None, "whole_turn_reference_text": turn["original_text"],
                "reference_scope": "Whole source turn; inward/max10s crop can omit boundary words. Not an ASR scoring reference.",
                "status": "machine_candidate_unvalidated", "human_boundary_role_qc": "not_performed",
                "primary_data": "blocked_pending_human_QC", "license": excerpt["license"]})
        processed_seconds += duration
    output_dir.mkdir(parents=True, exist_ok=True)
    _write(output_dir / "alignment.local.json", {"protocol": PROTOCOL, "allocation_tag": allocation_tag,
        "model": MODEL, "revision": MODEL_REVISION, "turns": all_intervals,
        "candidate_informant_spans": accepted, "rejections": dict(rejected),
        "human_boundary_role_qc": "not_performed", "primary_data": "blocked_pending_human_QC"})
    elapsed = time.monotonic() - start_time
    report = {"status": "forced_alignment_feasibility_only_unvalidated", "excerpts": len(local["excerpts"]),
              "aligned_reference_turns": len(all_intervals), "candidate_informant_spans": len(accepted),
              "rejected_target_turns": dict(rejected), "processed_audio_seconds": processed_seconds,
              "wall_seconds": elapsed, "real_time_factor": elapsed / processed_seconds,
              "min_log_confidence": min_log_confidence, "inward_margin": inward_margin,
              "confidence_threshold_validated": False, "human_boundary_role_qc": "not_performed",
              "primary_data": "blocked_pending_human_QC", "dialect_detector_training": False,
              "ASR_accuracy_evaluation": False, "versions": {key: version(key) for key in ["torch", "transformers", "ctc-segmentation"]}}
    _write(output_dir / "alignment-summary.local.json", report)
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--xml-zip", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    m = commands.add_parser("stage-model")
    m.add_argument("--model-dir", type=Path, required=True)
    v = commands.add_parser("validate-reference")
    v.add_argument("--pilot", type=Path, required=True)
    v.add_argument("--model-dir", type=Path, required=True)
    s = commands.add_parser("synthetic-control")
    s.add_argument("--output-dir", type=Path, required=True)
    a = commands.add_parser("align")
    a.add_argument("--pilot", type=Path, required=True)
    a.add_argument("--model-dir", type=Path, required=True)
    a.add_argument("--output-dir", type=Path, required=True)
    a.add_argument("--allocation-tag", required=True)
    a.add_argument("--allocated-run", action="store_true")
    a.add_argument("--min-log-confidence", type=float, default=-2.0)
    a.add_argument("--inward-margin", type=float, default=0.25)
    a.add_argument("--maximum-wall-seconds", type=float, default=1200.0)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        report = prepare(args.xml_zip, args.output_dir)
    elif args.command == "stage-model":
        staged = stage_model(args.model_dir)
        report = {k: staged[k] for k in ["model", "revision", "status", "bytes", "inference_run"]}
    elif args.command == "validate-reference":
        report = validate_reference(args.pilot, args.model_dir)
    elif args.command == "synthetic-control":
        report = synthetic_api_control(args.output_dir)
    else:
        report = align_allocated(args.pilot, args.model_dir, args.output_dir,
                                 args.allocation_tag, args.allocated_run,
                                 args.min_log_confidence, args.inward_margin, args.maximum_wall_seconds)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
