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


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--xml-zip", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    m = commands.add_parser("stage-model")
    m.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        report = prepare(args.xml_zip, args.output_dir)
    else:
        staged = stage_model(args.model_dir)
        report = {k: staged[k] for k in ["model", "revision", "status", "bytes", "inference_run"]}
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
