"""Bounded, speaker-disjoint CoVoST2 Portuguese→English reference acquisition.

Only public translation metadata is downloaded. Audio is reused from an existing
Common Voice archive after filename, transcript and contributor checks.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
import random
import subprocess
import tarfile
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

SOURCE = "https://dl.fbaipublicfiles.com/covost/covost_v2.pt_en.tsv.tar.gz"
PAPER = "https://arxiv.org/html/2007.10310"
REPOSITORY = "https://github.com/facebookresearch/covost"
HISTORICAL_REPO = "fixie-ai/covost2"
HISTORICAL_REVISION = "17c8c81e331e7a6929118121771a58c7ef7331d8"
FROZEN_CHALLENGE_SHA256 = "212b52125b5e42f7019d21bbe21bbcd78ed888c82309a8e3f39f022a8bb27cdc"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _text(value: str) -> str:
    # No punctuation/case rewriting when verifying a historical transcript join.
    return unicodedata.normalize("NFC", value).strip()


def _read_tsv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE))


def _download_metadata(destination: Path) -> None:
    import requests
    if destination.exists():
        return
    temporary = destination.with_suffix(".partial")
    try:
        with requests.get(SOURCE, stream=True, timeout=(20, 60)) as response:
            response.raise_for_status()
            size = 0
            with temporary.open("wb") as stream:
                for block in response.iter_content(1024 * 1024):
                    size += len(block)
                    if size > 32 * 1024 * 1024:
                        raise ValueError("Translation metadata exceeds 32 MiB safety bound")
                    stream.write(block)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def _translation_rows(archive: Path) -> tuple[list[dict], str]:
    with tarfile.open(archive, "r:gz") as stream:
        members = [m for m in stream if m.isfile() and Path(m.name).name == "covost_v2.pt_en.tsv"]
        if len(members) != 1 or members[0].size > 64 * 1024 * 1024:
            raise ValueError("Unexpected CoVoST metadata archive layout")
        data = stream.extractfile(members[0]).read()
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig")), delimiter="\t", quoting=csv.QUOTE_NONE))
    if not rows or not {"path", "translation", "split"}.issubset(rows[0]):
        raise ValueError("CoVoST translation TSV schema differs from audited contract")
    return rows, hashlib.sha256(data).hexdigest()


def _historical_metadata(output: Path) -> tuple[dict, dict]:
    """Fetch text/contributor metadata only, with publisher-reference crosschecks later."""
    import requests
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import HfApi
    api = HfApi()
    if api.dataset_info(HISTORICAL_REPO, timeout=30).sha != HISTORICAL_REVISION:
        raise ValueError("Processed historical metadata revision changed; re-audit before acquisition")
    cached = output / "historical-test-metadata.local.json"
    if cached.exists():
        rows = json.loads(cached.read_text())
    else:
        endpoint = "https://datasets-server.huggingface.co/rows"
        def page(offset):
            response = requests.get(endpoint, params={"dataset": HISTORICAL_REPO, "config": "pt_en",
                                                      "split": "test", "offset": offset, "length": 100}, timeout=30)
            response.raise_for_status()
            data = response.json()
            stripped = []
            for item in data["rows"]:
                row = item["row"]
                audio = row.get("audio") or []
                if audio and any(HISTORICAL_REVISION not in a.get("src", "") for a in audio):
                    raise ValueError("Dataset viewer returned a different historical source revision")
                if item.get("truncated_cells"):
                    raise ValueError("Dataset viewer truncated a historical reference cell")
                stripped.append({k: row[k] for k in ("client_id", "file", "sentence", "translation", "id")})
            return int(data["num_rows_total"]), stripped
        total, rows = page(0)
        if not 0 < total <= 20000:
            raise ValueError("Unexpected Portuguese historical test metadata size")
        with ThreadPoolExecutor(max_workers=4) as pool:
            for count, subset in pool.map(page, range(100, total, 100)):
                if count != total:
                    raise ValueError("Historical dataset pagination changed during acquisition")
                rows.extend(subset)
        if len(rows) != total:
            raise ValueError("Historical metadata pagination omitted rows")
        if api.dataset_info(HISTORICAL_REPO, timeout=30).sha != HISTORICAL_REVISION:
            raise ValueError("Historical dataset changed during acquisition")
        cached.write_text(json.dumps(rows, ensure_ascii=False) + "\n")
    index = {}
    for row in rows:
        name = Path(row["file"]).name
        if name in index:
            raise ValueError("Duplicate filename in historical processed metadata")
        index[name] = row
    return index, {"repository": HISTORICAL_REPO, "revision": HISTORICAL_REVISION,
                   "url": f"https://huggingface.co/datasets/{HISTORICAL_REPO}/tree/{HISTORICAL_REVISION}/pt_en",
                   "metadata_sha256": sha(cached), "rows": len(rows),
                   "provenance_tier": "public processed CoVoST2 copy; original publisher English TSV independently checked",
                   "audio_downloaded": False}


def _exclusions(paths: list[Path]) -> tuple[set[str], set[str], list[dict]]:
    speakers, texts, metadata = set(), set(), []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required detector exclusion manifest missing: {path}")
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        for record in rows:
            # Compare supplied contributor IDs only; no voice re-identification.
            identifier = record.get("speaker_id", "")
            if identifier.startswith("commonvoice") and ":" in identifier:
                speakers.add(identifier.split(":", 1)[1])
            if record.get("text"):
                texts.add(_text(record["text"]))
        metadata.append({"name": path.name, "sha256": sha(path), "rows": len(rows)})
    return speakers, texts, metadata


def acquire(cv_root: str | Path, output_root: str | Path, exclude_manifests: list[str | Path], *,
            limit: int = 150, per_speaker: int = 5,
            report_path: str | Path = "results/data/covost-audit.json") -> dict:
    if not 100 <= limit <= 200 or not 1 <= per_speaker <= 5:
        raise ValueError("Use a target of 100–200 clips and at most five clips per contributor")
    cv, output = Path(cv_root), Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    (output / "audio").mkdir(exist_ok=True)
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "status": "running",
              "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "implementation_sha256": sha(Path(__file__)),
              "source_url": SOURCE, "paper_url": PAPER, "repository_url": REPOSITORY,
              "reference_provenance": "professional human translators; publisher model-based quality checks and manual retranslation",
              "license": "CC0-1.0 per CoVoST2 publication/repository", "target_clips": limit,
              "per_contributor_cap": per_speaker, "duration_bounds_seconds": [3, 10],
              "selection": "original CoVoST test split, exact NFC/outer-whitespace transcript match, same contributor ID, detector-speaker exclusions, unique source text, deterministic speaker round-robin"}
    try:
        excluded, benchmark_texts, exclusions = _exclusions([Path(p) for p in exclude_manifests])
        if not exclusions:
            raise ValueError("At least one detector exclusion manifest is required")
        report.update(exclusion_manifests=exclusions, excluded_contributors=len(excluded))
        archive = output / "covost_v2.pt_en.tsv.tar.gz"
        _download_metadata(archive)
        translations, metadata_sha = _translation_rows(archive)
        historical, historical_audit = _historical_metadata(output)
        report.update(metadata_archive_sha256=sha(archive), translation_tsv_sha256=metadata_sha,
                      translation_rows=len(translations), historical_metadata=historical_audit)
        validated = {Path(r["path"]).name: r for r in _read_tsv(cv / "metadata/validated.tsv")}
        durations = {Path(r["clip"]).name: float(r["duration[ms]"]) / 1000
                     for r in _read_tsv(cv / "metadata/clip_durations.tsv")}
        rejected = collections.Counter()
        candidates = []
        seen_paths = set()
        for row in translations:
            filename = Path(row["path"]).name
            current = validated.get(filename)
            old = historical.get(filename)
            if row["split"] != "test":
                rejected["not_original_test_split"] += 1
            elif filename in seen_paths:
                rejected["duplicate_translation_path"] += 1
            elif current is None:
                rejected["filename_not_in_cv17_validated"] += 1
            elif old is None:
                rejected["missing_historical_reference_metadata"] += 1
            elif _text(old["translation"]) != _text(row["translation"]):
                rejected["historical_english_differs_from_original_publisher"] += 1
            elif _text(current["sentence"]) != _text(old["sentence"]):
                rejected["transcript_mismatch"] += 1
            elif not old["client_id"] or old["client_id"] != current["client_id"]:
                rejected["contributor_mismatch_or_missing"] += 1
            elif old["client_id"] in excluded:
                rejected["detector_contributor_overlap"] += 1
            elif not 3 <= durations.get(filename, 0) <= 10:
                rejected["duration_out_of_bounds_or_unknown"] += 1
            elif not _text(row["translation"]) or _text(row["translation"]).lower() in {"[untranslatable]", "untranslatable", "nan"}:
                rejected["missing_or_untranslatable_reference"] += 1
            else:
                candidates.append(dict(row, sentence=old["sentence"], client_id=old["client_id"],
                                       filename=filename, duration=durations[filename]))
                seen_paths.add(filename)
        report.update(join_eligible_rows=len(candidates), join_eligible_contributors=len({r["client_id"] for r in candidates}), rejected=dict(rejected))
        wanted = {r["filename"] for r in candidates}
        locations = {}
        audio_archives = sorted((cv / "archives").glob("pt_validated_*.tar"))
        if not audio_archives:
            raise FileNotFoundError("No existing CV17 validated audio archives")
        for source_archive in audio_archives:
            with tarfile.open(source_archive, "r:") as stream:
                for member in stream:
                    name = Path(member.name).name
                    if member.isfile() and name in wanted:
                        locations[name] = (source_archive, member.name, member.offset_data, member.size)
        report["audio_candidates_found"] = len(locations)
        buckets = collections.defaultdict(list)
        for row in candidates:
            if row["filename"] in locations:
                buckets[row["client_id"]].append(row)
        rng = random.Random(42)
        contributors = sorted(buckets)
        rng.shuffle(contributors)
        for bucket in buckets.values():
            bucket.sort(key=lambda r: r["filename"])
            rng.shuffle(bucket)
        selected, counts, seen_text = [], collections.Counter(), set()
        while len(selected) < limit and any(buckets.values()):
            changed = False
            for contributor in contributors:
                while buckets[contributor] and counts[contributor] < per_speaker and len(selected) < limit:
                    row = buckets[contributor].pop()
                    key = _text(row["sentence"])
                    if key in seen_text:
                        continue
                    selected.append(row)
                    seen_text.add(key)
                    counts[contributor] += 1
                    changed = True
                    break
            if not changed:
                break
        records = []
        for row in selected:
            source_archive, member_name, offset, size = locations[row["filename"]]
            destination = output / "audio" / row["filename"]
            with source_archive.open("rb") as stream:
                stream.seek(offset)
                data = stream.read(size)
            if len(data) != size:
                raise ValueError("Truncated existing audio archive member")
            destination.write_bytes(data)
            import soundfile as sf
            info = sf.info(destination)
            actual_duration = info.frames / info.samplerate
            if not 3 <= actual_duration <= 10 or abs(actual_duration - row["duration"]) > .05:
                raise ValueError(f"Audio duration verification failed for {row['filename']}")
            records.append({"id": "covost2:" + Path(row["filename"]).stem,
                            "path": str(destination.resolve()), "dataset": "covost2-pt-en",
                            "source": "CoVoST2 professional translations + exact matched historical CV17 clip",
                            "speaker_id": "covost2:" + row["client_id"], "recording_id": "covost2:" + row["client_id"],
                            "label": "pt", "label_level": "language_only",
                            "label_provenance": "dataset_source_language; no regional dialect inference",
                            "duration": actual_duration, "text": row["sentence"], "english": row["translation"],
                            "english_provenance": "professional_human:CoVoST2:paper_section_2.1",
                            "split": "test", "original_covost_split": row["split"],
                            "audio_sha256": hashlib.sha256(data).hexdigest(), "license": "CC0-1.0",
                            "reference_metadata_sha256": metadata_sha,
                            "historical_metadata_revision": HISTORICAL_REVISION,
                            "join_verification": "filename + NFC/outer-whitespace exact source transcript + exact contributor ID",
                            "audio_archive_member": member_name})
        manifest = output / "manifest.translation-test.jsonl"
        manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
        report.update(status="ready" if len(records) >= 100 else "insufficient_independent_support",
                      selected_clips=len(records), selected_contributors=len(counts),
                      minutes=sum(r["duration"] for r in records) / 60,
                      max_clips_per_contributor=max(counts.values(), default=0),
                      benchmark_source_text_overlap=sum(_text(r["text"]) in benchmark_texts for r in records),
                      detector_contributor_overlap=0, manifest_sha256=sha(manifest),
                      manifest_path=str(manifest.resolve()),
                      limitations=["National/regional dialect labels are not supplied by this translation challenge.",
                                   "Contributor disjointness compares supplied IDs, not voice identity across accounts.",
                                   "Single human translations are imperfect references; publisher QA is not our bilingual reannotation.",
                                   "Pretrained-model exposure to public Common Voice/CoVoST cannot be ruled out."])
    except Exception as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def prepare_study(source: str | Path, destination: str | Path, *,
                  report_path: str | Path = "results/data/covost-study-protocol.json") -> dict:
    """Freeze internal 50-dev/100-test groups before any downstream quality run."""
    source, destination = Path(source), Path(destination)
    source_hash = sha(source)
    if source_hash != FROZEN_CHALLENGE_SHA256:
        raise ValueError("Original CoVoST challenge differs from the frozen v1 hash")
    if destination.resolve() == source.resolve() or destination.exists():
        raise FileExistsError("Study destination must be fresh and distinct from the original challenge")
    rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    contributors = sorted({r["speaker_id"] for r in rows})
    if len(rows) != 150 or len(contributors) != 150 or any(r["split"] != "test" for r in rows):
        raise ValueError("Study v1 requires the 150-record/150-contributor original official test challenge")
    random.Random(42).shuffle(contributors)
    dev = set(contributors[:50])
    study = []
    for record in rows:
        row = dict(record)
        row["original_official_split"] = record["split"]
        row["split"] = "dev" if record["speaker_id"] in dev else "test"
        row["study_protocol"] = "covost-internal-study-v1-seed42-50dev100test"
        study.append(row)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in study))
    if sha(source) != source_hash:
        raise ValueError("Original challenge changed during study partitioning")
    counts = collections.Counter(r["split"] for r in study)
    protocol = {"protocol_id": "covost-internal-study-v1-seed42-50dev100test",
                "created_at": datetime.now(timezone.utc).isoformat(), "status": "frozen_before_quality_inspection",
                "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "implementation_sha256": sha(Path(__file__)), "source_manifest_sha256": source_hash,
                "original_manifest_preserved": True, "study_manifest_sha256": sha(destination),
                "study_manifest_path": str(destination.resolve()), "seed": 42,
                "split_rule": "sort supplied contributor IDs; Random(42).shuffle; first 50 dev, remaining 100 sealed test",
                "original_official_split": "test", "internal_split_counts": dict(counts),
                "split_kind": "internal study partition; not the official CoVoST benchmark split",
                "cross_split_contributor_overlap": 0,
                "dev_group_digest": hashlib.sha256(json.dumps(sorted(dev)).encode()).hexdigest(),
                "test_group_digest": hashlib.sha256(json.dumps(sorted(set(contributors)-dev)).encode()).hexdigest(),
                "selection": {"upstream_asr_conditioning": "CV17/regional development Portuguese WER only",
                              "translation": "50-group study dev; maximize chrF++, then SacreBLEU, then lower measured runtime on exact metric ties",
                              "claim": "best observed development metrics; no proof of universal or statistically significant superiority"},
                "test_gate": "Record frozen chosen pipeline/checkpoint/runtime/prompt policy before evaluating the 100 sealed-test contributors. Never select or tune from sealed-test scores.",
                "boundary": "Procedural evaluation policy; local files remain technically readable. No technical security seal is claimed.",
                "references": "Published professional-human English; original publisher test membership retained in each local row."}
    report = Path(report_path)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(protocol, indent=2) + "\n")
    return protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cv-root", type=Path)
    parser.add_argument("--prepare-study", type=Path, help="Partition frozen 150-record challenge into internal 50-dev/100-test study")
    parser.add_argument("--output", type=Path, default=Path(".artifacts/data/covost2"))
    parser.add_argument("--exclude", action="append", type=Path, default=[])
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.prepare_study:
        result = prepare_study(args.prepare_study, args.output / "manifest.translation-study.jsonl",
                               report_path=args.report or "results/data/covost-study-protocol.json")
    else:
        if args.cv_root is None or not args.exclude:
            parser.error("Acquisition requires --cv-root and at least one --exclude manifest")
        result = acquire(args.cv_root, args.output, args.exclude, limit=args.limit,
                         report_path=args.report or "results/data/covost-audit.json")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
