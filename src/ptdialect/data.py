"""Auditable local acquisition; raw speech and reference text never enter Git.

Public original-distribution VoxForge and an audited historical CC0 Common Voice
release are supported. Local use never entails redistributing raw speech data.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
import threading
import urllib.parse
import urllib.request
import wave

VOXFORGE_URL = "http://www.repository.voxforge1.org/downloads/pt/Trunk/Audio/Main/16kHz_16bit/"
FIELDS = ("id", "path", "dataset", "source", "recording_id", "speaker_id", "label", "label_level", "label_provenance", "duration", "text", "english", "split")


def load_manifest(path: str | Path) -> list[dict]:
    """Read canonical records without inventing labels, durations, or split IDs."""
    records = []
    seen = set()
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = set(FIELDS) - row.keys()
            if missing:
                raise ValueError(f"line {line_no}: missing {sorted(missing)}")
            if row["id"] in seen:
                raise ValueError(f"line {line_no}: duplicate record ID")
            if not Path(row["path"]).is_absolute():
                raise ValueError(f"line {line_no}: audio path must be absolute")
            if not row["label_provenance"] or not row["speaker_id"] or not row["recording_id"]:
                raise ValueError(f"line {line_no}: missing provenance/group IDs")
            if float(row["duration"]) <= 0:
                raise ValueError(f"line {line_no}: nonpositive duration")
            if row["split"] not in {"train", "dev", "test", "exploratory"}:
                raise ValueError(f"line {line_no}: unknown split")
            seen.add(row["id"])
            records.append(row)
    return records


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ByteBudget:
    """Thread-safe hard bound on aggregate local acquisition bytes."""
    def __init__(self, limit: int, used: int = 0):
        self.limit, self.used = limit, used
        self.lock = threading.Lock()
        if used > limit:
            raise ValueError("existing local corpus already exceeds byte budget")

    def reserve(self, count: int) -> None:
        with self.lock:
            if self.used + count > self.limit:
                raise ValueError("aggregate acquisition byte budget exhausted")
            self.used += count

    def release(self, count: int) -> None:
        with self.lock:
            self.used -= count


def download(url: str, destination: Path, max_bytes: int, budget: ByteBudget | None = None) -> dict:
    """Resume a public unauthenticated transfer and verify its declared length.

    Interrupted transfers retain .part files. A server ignoring Range causes a
    safe full restart. Existing completed files are rehashed for provenance.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return {"url": url, "bytes": destination.stat().st_size, "sha256": _sha256(destination), "cached": True}
    part = destination.with_suffix(destination.suffix + ".part")
    offset = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "PortugueseDialectLab/0.1 (public research download)"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
        if offset and response.status != 206:
            if budget:
                budget.release(offset)
            offset = 0
        length = response.headers.get("Content-Length")
        expected_final = offset + int(length) if length else None
        if length and expected_final > max_bytes:
            raise ValueError("download exceeds byte limit")
        mode = "ab" if offset else "wb"
        with part.open(mode) as handle:
            while block := response.read(1024 * 1024):
                offset += len(block)
                if offset > max_bytes:
                    raise ValueError("download exceeds byte limit")
                if budget:
                    budget.reserve(len(block))
                handle.write(block)
        if expected_final is not None and offset != expected_final:
            raise ValueError("incomplete download")
        expected = response.headers.get("Content-Range")
        if expected and offset != int(expected.rsplit("/", 1)[1]):
            raise ValueError("incomplete ranged download")
    part.replace(destination)
    return {"url": url, "bytes": destination.stat().st_size, "sha256": _sha256(destination), "cached": False}


def _vox_metadata(text: str) -> dict:
    return {match.group(1).strip(): match.group(2).strip() for match in re.finditer(r"^([^:\n]+):([^\n]*)", text, re.M)}


def _vox_label(dialect: str) -> str | None:
    # These are exact supplied variety descriptions, including the original typo.
    normalized = dialect.casefold().strip()
    return {
        "portugês do brasil": "pt-BR", "português do brasil": "pt-BR",
        "portugês de portugal": "pt-PT", "português de portugal": "pt-PT",
        "brazilian portuguese": "pt-BR", "português brasileiro": "pt-BR", "european portuguese": "pt-PT",
    }.get(normalized)


def _read_vox_archive(archive: Path, audio_root: Path, budget: ByteBudget | None = None) -> tuple[list[dict], dict]:
    session = archive.name.removesuffix(".tgz")
    with tarfile.open(archive, "r:gz") as tar:
        members = {member.name: member for member in tar.getmembers() if member.isfile()}
        def read_suffix(suffix: str) -> str:
            candidates = [name for name in members if (name.endswith(suffix) or name == suffix.lstrip("/"))]
            if len(candidates) != 1:
                raise ValueError(f"expected one {suffix}; found {len(candidates)}")
            raw = tar.extractfile(members[candidates[0]]).read()
            try:
                return raw.decode("utf-8")
            except UnicodeDecodeError:
                return raw.decode("latin-1")
        metadata = _vox_metadata(read_suffix("/etc/README"))
        license_text = read_suffix("/LICENSE")
        if "GNU General Public License" not in license_text:
            raise ValueError("archive does not explicitly supply GNU GPL permission")
        username = metadata.get("User Name", "").casefold().strip()
        dialect = metadata.get("Pronunciation dialect", "")
        label = _vox_label(dialect)
        version = re.search(r"either version (\d+) of the License", license_text)
        license_id = f"GPL-{version.group(1)}.0-or-later" if version else "GNU GPL; exact version unresolved; original archive LICENSE retained"
        audit = {"archive": archive.name, "dialect": dialect, "label": label, "speaker_present": bool(username), "license": license_id, "records": 0}
        if not username or username in {"anonymous", "anon", "unknown", "n/a"} or not label:
            audit["excluded"] = "missing/unreliable speaker account or unrecognized explicit dialect"
            return [], audit
        # Hash public account labels; do not publish original user names.
        speaker = "voxforge:" + hashlib.sha256(username.encode()).hexdigest()[:24]
        prompts = {}
        for line in read_suffix("/etc/PROMPTS").splitlines():
            if " " in line:
                stem, text = line.split(" ", 1)
                prompts[Path(stem).name] = text
        records = []
        for name, member in sorted(members.items()):
            if not name.endswith(".wav"):
                continue
            raw = tar.extractfile(member).read()
            with wave.open(io.BytesIO(raw)) as wav:
                duration = wav.getnframes() / wav.getframerate()
                sample_rate = wav.getframerate()
            if duration <= 0:
                continue
            stem = Path(name).stem
            target = audio_root / session / (stem + ".wav")
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                if budget:
                    budget.reserve(len(raw))
                target.write_bytes(raw)
            records.append({
                "id": f"voxforge:{session}:{stem}", "path": str(target.resolve()),
                "dataset": "voxforge-pt", "source": "VoxForge original distribution",
                "recording_id": "voxforge:" + session, "speaker_id": speaker,
                "label": label, "label_level": "variety",
                "label_provenance": "self_report:archive/etc/README:Pronunciation dialect",
                "duration": duration, "text": prompts.get(stem), "english": None,
                "split": "exploratory", "original_dialect": dialect,
                "license": audit["license"], "audio_sha256": hashlib.sha256(raw).hexdigest(),
                "sample_rate": sample_rate,
            })
        audit["records"] = len(records)
        return records, audit


def summarize(records: list[dict]) -> dict:
    labels = {}
    for label in sorted({r["label"] for r in records}):
        rows = [r for r in records if r["label"] == label]
        speakers = {r["speaker_id"] for r in rows}
        labels[label] = {"clips": len(rows), "speakers": len(speakers), "sessions": len({r["recording_id"] for r in rows}), "seconds": sum(r["duration"] for r in rows), "candidate_primary": len(speakers) >= 20 and sum(r["duration"] for r in rows) >= 600}
    assignments = defaultdict(set)
    for row in records:
        assignments[row["speaker_id"]].add(row["label"])
    return {"records": len(records), "labels": labels, "cross_label_speakers": sum(len(x) > 1 for x in assignments.values()), "note": "Candidate eligibility only. Coordinator must verify grouped splits, usable duration, duplicate audio, and speaker-label consistency."}


def acquire_voxforge(root: Path, evidence: Path, workers: int = 6, limit_gb: float = 2.0) -> dict:
    root = root.resolve() / "voxforge_pt"
    root.mkdir(parents=True, exist_ok=True)
    listing = urllib.request.urlopen(VOXFORGE_URL, timeout=30).read().decode()
    (root / "listing.html").write_text(listing)
    filenames = sorted(set(re.findall(r'href="([^"/]+\.tgz)"', listing)))
    if not filenames:
        raise ValueError("no archives in original distribution listing")
    byte_limit = int(limit_gb * 1024 ** 3)
    budget = ByteBudget(byte_limit, sum(p.stat().st_size for p in root.rglob("*") if p.is_file()))
    records, audits, errors = [], [], []
    def acquire(filename: str):
        path = root / "archives" / filename
        provenance = download(VOXFORGE_URL + urllib.parse.quote(filename), path, min(byte_limit, 100 * 1024 ** 2), budget)
        rows, audit = _read_vox_archive(path, root / "audio", budget)
        audit.update(provenance)
        return rows, audit
    with ThreadPoolExecutor(max_workers=workers) as executor:
        jobs = {executor.submit(acquire, filename): filename for filename in filenames}
        for completed, job in enumerate(as_completed(jobs), 1):
            try:
                rows, audit = job.result()
                records.extend(rows); audits.append(audit)
            except Exception as error:
                errors.append({"archive": jobs[job], "error": f"{type(error).__name__}: {error}"})
            if completed % 50 == 0:
                print(json.dumps({"archives_completed": completed, "of": len(filenames), "records": len(records), "errors": len(errors)}), flush=True)
    actual_bytes = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
    if actual_bytes > byte_limit:
        raise ValueError(f"local corpus {actual_bytes} exceeds budget {byte_limit}")
    records.sort(key=lambda row: row["id"])
    manifest = root / "manifest.raw.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
    summary = summarize(records)
    summary.update({"source_url": VOXFORGE_URL, "archives_listed": len(filenames), "archives_processed": len(audits), "errors": errors, "local_bytes": actual_bytes, "manifest": str(manifest)})
    _write_json(root / "archive_audit.local.json", audits)
    _write_json(evidence, summary)
    return summary


def audit_common_voice(metadata: Path, evidence: Path) -> dict:
    durations = {}
    with (metadata / "clip_durations.tsv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE):
            durations[row["clip"]] = float(row["duration[ms]"]) / 1000
    groups = defaultdict(lambda: {"clips": 0, "speakers": set(), "seconds": 0.0})
    accents = defaultdict(set)
    with (metadata / "validated.tsv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE):
            group = groups[row["variant"] or "UNLABELED"]
            group["clips"] += 1
            group["speakers"].add(row["client_id"])
            group["seconds"] += durations.get(row["path"], 0)
            if row.get("accents"):
                accents[row["accents"]].add(row["client_id"])
    result = {"source": "fsicoli/common_voice_17_0 public metadata only", "audio_acquisition": "blocked_access_terms_review", "variants": {key: {**value, "speakers": len(value["speakers"])} for key, value in groups.items()}, "regional_descriptions": {key: len(value) for key, value in sorted(accents.items())}, "warning": "Self-report, sparse regional annotations. No audio acquired. Current official distribution is exclusive to MDC; mirror license label does not settle permitted distribution route."}
    _write_json(evidence, result)
    return result



CV_REPO = "fsicoli/common_voice_17_0"
CV_REVISION = "8262c16bf297c87a9cd88c51997c4758ed7a8ba2"


def acquire_common_voice(root: Path, evidence: Path, br_speakers: int = 58,
                         clips_per_speaker: int = 30, min_duration: float = 3.0,
                         limit_gb: float = 7.0) -> dict:
    """Bounded local use of the public historical CC0 release-17 mirror.

    See docs/data/COMMON_VOICE_HISTORICAL_BASIS.md before enabling. Never
    authenticate to, bypass an access gate on, or redistribute this corpus.
    All selected speakers are chosen before downstream model evaluation.
    """
    root = root.resolve() / "common_voice_17_0"
    metadata = root / "metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    budget = ByteBudget(int(limit_gb * 1024 ** 3), sum(p.stat().st_size for p in root.rglob("*") if p.is_file()))
    base = f"https://huggingface.co/datasets/{CV_REPO}/resolve/{CV_REVISION}/"
    for filename in ["validated.tsv", "clip_durations.tsv"]:
        download(base + "transcript/pt/" + filename, metadata / filename, 100 * 1024 ** 2, budget)
    with (metadata / "clip_durations.tsv").open(encoding="utf-8") as handle:
        durations = {r["clip"]: float(r["duration[ms]"]) / 1000 for r in csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)}
    with (metadata / "validated.tsv").open(encoding="utf-8") as handle:
        supplied = list(csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))
    variants = {"Portuguese (Brasil)": "pt-BR", "Portuguese (Portugal)": "pt-PT"}
    account_labels = defaultdict(set)
    for row in supplied:
        if row["variant"] in variants:
            account_labels[row["client_id"]].add(variants[row["variant"]])
    grouped = defaultdict(list)
    for row in supplied:
        if (row["variant"] in variants and row["client_id"] and
            len(account_labels[row["client_id"]]) == 1 and
            durations.get(row["path"], 0) >= min_duration):
            grouped[(variants[row["variant"]], row["client_id"])].append(row)
    br_ids = sorted((speaker for label, speaker in grouped if label == "pt-BR"),
                    key=lambda value: hashlib.sha256(("17:" + value).encode()).hexdigest())[:br_speakers]
    br_ids = set(br_ids)
    selected = {}
    for (label, speaker), rows in grouped.items():
        if label == "pt-BR" and speaker not in br_ids:
            continue
        rows.sort(key=lambda row: hashlib.sha256(("17:" + row["path"]).encode()).hexdigest())
        for row in rows[:clips_per_speaker]:
            selected[row["path"]] = row
    provenance = []
    # Only the validated shards are used; mirror train.tsv is a nonstandard
    # supertrain and differs from the original publisher training split.
    for shard in range(4):
        filename = f"pt_validated_{shard}.tar"
        print(json.dumps({"downloading_shard": filename, "selected_clips": len(selected)}), flush=True)
        archive = root / "archives" / filename
        provenance.append(download(base + "audio/pt/validated/" + filename, archive, 1500 * 1024 ** 2, budget))
        with tarfile.open(archive, "r:") as tar:
            for member in tar:
                basename = Path(member.name).name
                if member.isfile() and basename in selected:
                    target = root / "audio" / basename
                    if not target.exists():
                        raw = tar.extractfile(member).read()
                        budget.reserve(len(raw))
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(raw)
    records, missing = [], []
    for basename, row in sorted(selected.items()):
        target = root / "audio" / basename
        if not target.exists():
            missing.append(basename)
            continue
        speaker = "commonvoice17:" + row["client_id"]
        records.append({
            "id": "commonvoice17:" + Path(basename).stem, "path": str(target.resolve()),
            "dataset": "common-voice-17-pt", "source": "Common Voice 17 validated (historical public CC0 mirror)",
            "recording_id": speaker, "speaker_id": speaker,
            "label": variants[row["variant"]], "label_level": "variety",
            "label_provenance": "self_report:CommonVoice17:variant",
            "duration": durations[basename], "text": row["sentence"], "english": None,
            "split": "exploratory", "original_variant": row["variant"],
            "original_accent": row["accents"], "sentence_id": row["sentence_id"],
            "license": "CC0-1.0 (historical original release; unofficial mirror)",
            "source_revision": CV_REVISION, "audio_sha256": _sha256(target),
            "session_provenance": "not supplied; conservatively group all contributor recordings together",
        })
    manifest = root / "manifest.raw.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
    summary = summarize(records)
    summary.update({"source_repo": CV_REPO, "source_revision": CV_REVISION,
        "manifest": str(manifest), "missing_selected_audio": missing,
        "selection": {"br_speakers": br_speakers, "clips_per_speaker": clips_per_speaker,
                      "minimum_seconds": min_duration, "seed": 17,
                      "method": "all eligible pt-PT accounts; SHA256 order for bounded pt-BR accounts and clips"},
        "download_provenance": provenance,
        "warning": "Broad self-reported variety task only; no valid claim of 30-dialect coverage. Current MDC exclusive distribution differs from historical CC0 release. No raw data redistribution."})
    _write_json(evidence, summary)
    return summary




def prepare_common_voice_regional(root: Path, mapping_evidence: Path, evidence: Path,
                                  clips_per_speaker: int = 20, min_duration: float = 3.0) -> dict:
    """Re-extract five explicit, nonoverlapping regional self-report categories.

    Reads cached release-17 validated tar shards only. No additional download,
    no pseudo-labeling, and no regional inference from national variety labels.
    """
    root = root.resolve() / "common_voice_17_0"
    archives = [root / "archives" / f"pt_validated_{i}.tar" for i in range(4)]
    if not all(path.exists() for path in archives):
        raise ValueError("all four completed cached validated shards are required")
    mapping = json.loads(mapping_evidence.read_text(encoding="utf-8"))["classes"]
    identities = {"br_carioca": "pt-BR-rio_janeiro", "br_minas_gerais": "pt-BR-minas_gerais",
                  "br_paulistano": "pt-BR-sao_paulo", "br_sao_paulo_interior": "pt-BR-interior_sp",
                  "br_northeastern": "pt-BR-nordeste"}
    string_to_label = {}
    for category, target in identities.items():
        for original in mapping[category]["original_descriptions"]:
            if original["text"] in string_to_label:
                raise ValueError("overlapping exact-description mapping")
            string_to_label[original["text"]] = target
    with (root / "metadata" / "clip_durations.tsv").open(encoding="utf-8") as handle:
        durations = {r["clip"]: float(r["duration[ms]"]) / 1000 for r in csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)}
    with (root / "metadata" / "validated.tsv").open(encoding="utf-8") as handle:
        supplied = list(csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))
    account_labels = defaultdict(set)
    for row in supplied:
        if row["accents"] in string_to_label:
            account_labels[row["client_id"]].add(string_to_label[row["accents"]])
    grouped = defaultdict(list)
    for row in supplied:
        if (row["accents"] in string_to_label and row["client_id"] and
            len(account_labels[row["client_id"]]) == 1 and
            durations.get(row["path"], 0) >= min_duration):
            grouped[(string_to_label[row["accents"]], row["client_id"])].append(row)
    selected = {}
    for group, rows in grouped.items():
        rows.sort(key=lambda row: hashlib.sha256(("17:" + row["path"]).encode()).hexdigest())
        for row in rows[:clips_per_speaker]:
            selected[row["path"]] = (group[0], row)
    extra_budget = ByteBudget(1024 ** 3)
    for archive in archives:
        with tarfile.open(archive, "r:") as tar:
            for member in tar:
                basename = Path(member.name).name
                if member.isfile() and basename in selected:
                    target = root / "audio" / basename
                    if not target.exists():
                        raw = tar.extractfile(member).read()
                        extra_budget.reserve(len(raw))
                        target.write_bytes(raw)
    records, missing = [], []
    for basename, (label, row) in sorted(selected.items()):
        target = root / "audio" / basename
        if not target.exists():
            missing.append(basename)
            continue
        speaker = "commonvoice17:" + row["client_id"]
        records.append({"id": "commonvoice17:" + Path(basename).stem,
            "path": str(target.resolve()), "dataset": "common-voice-17-pt",
            "source": "Common Voice 17 validated (historical public CC0 mirror)",
            "recording_id": speaker, "speaker_id": speaker,
            "label": label, "label_level": "regional_self_report",
            "label_provenance": "self_report:CommonVoice17:accents:exact_reviewed_mapping",
            "duration": durations[basename], "text": row["sentence"], "english": None,
            "split": "exploratory", "country": "BR", "parent_label": "pt-BR",
            "original_variant": row["variant"], "original_accent": row["accents"],
            "sentence_id": row["sentence_id"], "source_revision": CV_REVISION,
            "audio_sha256": _sha256(target),
            "license": "CC0-1.0 (historical original release; unofficial mirror)",
            "session_provenance": "not supplied; all contributor recordings grouped together"})
    manifest = root / "manifest.regional.raw.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
    summary = summarize(records)
    summary.update({"manifest": str(manifest), "mapping_evidence": str(mapping_evidence),
        "missing_selected_audio": missing, "extra_audio_bytes": extra_budget.used,
        "selection": {"clips_per_speaker": clips_per_speaker, "minimum_seconds": min_duration,
                      "seed": 17, "ambiguous_multi_region_accounts_excluded": sum(len(x) > 1 for x in account_labels.values())},
        "status": "exploratory_only", "warning": "No regional class meets the preregistered 20-speaker primary threshold. Self-report, heterogeneous geographic scopes and sparse speakers limit generalization. No held-out scoring performed by acquisition worker."})
    _write_json(evidence, summary)
    return summary




def acquire_common_voice22_regional(root: Path, mapping_file: Path, evidence: Path,
                                    clips_per_speaker: int = 20,
                                    min_duration: float = 3.0) -> dict:
    """Acquire two separate regional tracks from published CV22 subsets.

    Source metadata and public historical CC0 basis must be audited first.
    No original CV17 manifest, split, or scored result is changed.
    """
    data_root = root.resolve()
    root = data_root / "common_voice_22_0"
    metadata = root / "metadata"
    config = json.loads(mapping_file.read_text(encoding="utf-8"))
    repo, revision = config["source_repo"], config["revision"]
    base = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/"
    budget = ByteBudget(15 * 1024 ** 3, sum(p.stat().st_size for p in data_root.rglob("*") if p.is_file()))
    for filename in ["train.tsv", "dev.tsv", "test.tsv", "clip_durations.tsv"]:
        download(base + "transcript/pt/" + filename, metadata / filename, 100 * 1024 ** 2, budget)
    with (metadata / "clip_durations.tsv").open(encoding="utf-8") as handle:
        durations = {r["clip"]: float(r["duration[ms]"]) / 1000 for r in csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)}
    supplied = {}
    for filename in ["train.tsv", "dev.tsv", "test.tsv"]:
        with (metadata / filename).open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE):
                supplied.setdefault(row["path"], row)
    identities = {"br_carioca": "pt-BR-rio_janeiro", "br_minas_gerais": "pt-BR-minas_gerais",
                  "br_paulistano": "pt-BR-sao_paulo", "br_sao_paulo_interior": "pt-BR-interior_sp",
                  "br_northeastern": "pt-BR-nordeste",
                  "br_sao_paulo_state": "pt-BR-sao_paulo_state_self_report",
                  "br_southern": "pt-BR-south_self_report"}
    tracks = {}
    for track, categories in config["tracks"].items():
        exact = {original: identities[category] for category in categories
                 for original in config["classes"][category]["descriptions"]}
        account_labels = defaultdict(set)
        for row in supplied.values():
            if row["accents"] in exact:
                account_labels[row["client_id"]].add(exact[row["accents"]])
        grouped = defaultdict(list)
        for row in supplied.values():
            if (row["accents"] in exact and row["client_id"] and
                len(account_labels[row["client_id"]]) == 1 and
                durations.get(row["path"], 0) >= min_duration):
                grouped[(exact[row["accents"]], row["client_id"])].append(row)
        selected = {}
        for (label, speaker), rows in grouped.items():
            rows.sort(key=lambda row: hashlib.sha256(("17:" + row["path"]).encode()).hexdigest())
            for row in rows[:clips_per_speaker]:
                selected[row["path"]] = (label, row)
        tracks[track] = {"selected": selected, "ambiguous_accounts": sum(len(x) > 1 for x in account_labels.values())}
    all_selected = set().union(*(set(track["selected"]) for track in tracks.values()))
    provenance = []
    for split in ["train", "dev", "test"]:
        filename = f"pt_{split}_0.tar"
        print(json.dumps({"downloading_cv22_shard": filename, "selected_audio": len(all_selected)}), flush=True)
        archive = root / "archives" / filename
        provenance.append(download(base + f"audio/pt/{split}/" + filename, archive, 1024 ** 3, budget))
        with tarfile.open(archive, "r:") as tar:
            for member in tar:
                basename = Path(member.name).name
                if member.isfile() and basename in all_selected:
                    target = root / "audio" / basename
                    if not target.exists():
                        raw = tar.extractfile(member).read()
                        budget.reserve(len(raw))
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(raw)
    reports = {}
    for track, info in tracks.items():
        records, missing = [], []
        for basename, (label, row) in sorted(info["selected"].items()):
            target = root / "audio" / basename
            if not target.exists():
                missing.append(basename)
                continue
            # Stable raw contributor suffix; older frozen CV17 manifests need namespace normalization for cross-release joins.
            speaker = "commonvoice:" + row["client_id"]
            records.append({"id": "commonvoice22:" + Path(basename).stem,
                "path": str(target.resolve()), "dataset": "common-voice-22-pt",
                "source": "Common Voice22 original published subset union (historical CC0 mirror)",
                "recording_id": speaker, "speaker_id": speaker, "label": label,
                "label_level": "regional_self_report" if track == "fine" else "broad_regional_self_report",
                "label_provenance": "self_report:CommonVoice22:accents:exact_reviewed_mapping",
                "duration": durations[basename], "text": row["sentence"], "english": None,
                "split": "exploratory", "country": "BR", "parent_label": "pt-BR",
                "original_variant": row["variant"], "original_accent": row["accents"],
                "sentence_id": row["sentence_id"], "source_revision": revision,
                "audio_sha256": _sha256(target), "license": "CC0-1.0 (historical original release; unofficial mirror)",
                "session_provenance": "not supplied; all contributor recordings grouped together"})
        manifest = root / f"manifest.regional_{track}.raw.jsonl"
        manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
        report = summarize(records)
        report.update({"manifest": str(manifest), "missing_selected_audio": missing,
                       "ambiguous_accounts_excluded": info["ambiguous_accounts"]})
        reports[track] = report
    result = {"source_repo": repo, "source_revision": revision, "mapping_file": str(mapping_file),
              "published_metadata_rows": len(supplied), "tracks": reports,
              "download_provenance": provenance, "aggregate_data_bytes_budget": budget.limit,
              "selection": {"minimum_seconds": min_duration, "clips_per_speaker": clips_per_speaker, "seed": 17},
              "warning": "Two separate regional tracks. No universal dialect ontology; no scored accuracy. CV22 overlaps older CV17 recordings/accounts, so it is not an independent external validation source. Root must freeze fresh grouped protocols without tuning older tests."}
    _write_json(evidence, result)
    return result




def prepare_common_voice22_hierarchical(root: Path, evidence: Path,
                                        pt_speakers: int = 30,
                                        clips_per_speaker: int = 30) -> dict:
    """Add a separately selected explicit pt-PT cohort from cached CV22 audio.

    The resulting three outputs have mixed resolution: two BR regions and an
    unspecified PT variety. It is explicitly exploratory as a hierarchy, not a
    uniform three-dialect benchmark or a new independent external source.
    """
    root = root.resolve() / "common_voice_22_0"
    broad = load_manifest(root / "manifest.regional_broad.raw.jsonl")
    br_accounts = {row["speaker_id"].split(":", 1)[1] for row in broad}
    supplied = {}
    for split in ["train", "dev", "test"]:
        with (root / "metadata" / f"{split}.tsv").open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE):
                supplied.setdefault(row["path"], row)
    with (root / "metadata" / "clip_durations.tsv").open(encoding="utf-8") as handle:
        durations = {r["clip"]: float(r["duration[ms]"]) / 1000 for r in csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)}
    variants = defaultdict(set)
    for row in supplied.values():
        if row["variant"] in {"Portuguese (Brasil)", "Portuguese (Portugal)"}:
            variants[row["client_id"]].add(row["variant"])
    grouped = defaultdict(list)
    for row in supplied.values():
        if (row["variant"] == "Portuguese (Portugal)" and row["client_id"] and
            row["client_id"] not in br_accounts and len(variants[row["client_id"]]) == 1 and
            durations.get(row["path"], 0) >= 3.0):
            grouped[row["client_id"]].append(row)
    chosen = sorted(grouped, key=lambda value: hashlib.sha256(("17:" + value).encode()).hexdigest())[:pt_speakers]
    selected = {}
    for account in chosen:
        rows = sorted(grouped[account], key=lambda row: hashlib.sha256(("17:" + row["path"]).encode()).hexdigest())
        for row in rows[:clips_per_speaker]:
            selected[row["path"]] = row
    extra_budget = ByteBudget(1024 ** 3)
    for split in ["train", "dev", "test"]:
        archive = root / "archives" / f"pt_{split}_0.tar"
        if not archive.exists():
            raise ValueError("completed cached CV22 original-subset archives required")
        with tarfile.open(archive, "r:") as tar:
            for member in tar:
                basename = Path(member.name).name
                if member.isfile() and basename in selected:
                    target = root / "audio" / basename
                    if not target.exists():
                        raw = tar.extractfile(member).read()
                        extra_budget.reserve(len(raw)); target.write_bytes(raw)
    pt_rows, missing = [], []
    revision = "ae911de250fe9375d08e2daa2105b671d659d446"
    for basename, row in sorted(selected.items()):
        target = root / "audio" / basename
        if not target.exists():
            missing.append(basename); continue
        speaker = "commonvoice:" + row["client_id"]
        pt_rows.append({"id": "commonvoice22:" + Path(basename).stem,
            "path": str(target.resolve()), "dataset": "common-voice-22-pt",
            "source": "Common Voice22 original published subset union (historical CC0 mirror)",
            "recording_id": speaker, "speaker_id": speaker,
            "label": "pt-PT-unspecified", "label_level": "hierarchical_mixed_resolution",
            "label_provenance": "self_report:CommonVoice22:variant:Portuguese(Portugal);regional_unspecified",
            "duration": durations[basename], "text": row["sentence"], "english": None,
            "split": "exploratory", "country": "PT", "parent_label": "pt-PT",
            "original_variant": row["variant"], "original_accent": row["accents"],
            "sentence_id": row["sentence_id"], "source_revision": revision,
            "audio_sha256": _sha256(target), "license": "CC0-1.0 (historical original release; unofficial mirror)",
            "session_provenance": "not supplied; all contributor recordings grouped together"})
    combined = []
    for original in broad:
        row = dict(original)
        row["original_label_level"] = row["label_level"]
        row["label_level"] = "hierarchical_mixed_resolution"
        combined.append(row)
    combined.extend(pt_rows)
    combined.sort(key=lambda row: row["id"])
    if len({row["id"] for row in combined}) != len(combined):
        raise ValueError("duplicate audio records across hierarchy cohorts")
    if {row["speaker_id"] for row in broad} & {row["speaker_id"] for row in pt_rows}:
        raise ValueError("overlapping broad BR and PT contributor cohorts")
    manifest = root / "manifest.hierarchical_mixed.raw.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in combined), encoding="utf-8")
    report = summarize(combined)
    report.update({"manifest": str(manifest), "status": "mixed_resolution_hierarchical_exploratory",
        "parent_mapping": {"pt-BR-sao_paulo_state_self_report": "pt-BR",
                           "pt-BR-south_self_report": "pt-BR", "pt-PT-unspecified": "pt-PT"},
        "pt_eligible_contributors": len(grouped), "pt_selected_contributors": len(chosen),
        "pt_clips_per_contributor_cap": clips_per_speaker, "minimum_seconds": 3.0, "seed": 17,
        "extra_audio_bytes": extra_budget.used, "missing_selected_audio": missing,
        "warning": "Three mixed-resolution outputs: two broad BR regional self-reports and one unspecified PT variety. No second PT region is invented. Parent-country/variety scores and within-BR regional scores must be reported separately. Related-source overlap with CV17 remains."})
    _write_json(evidence, report)
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    vox = sub.add_parser("voxforge")
    vox.add_argument("--root", type=Path, required=True)
    vox.add_argument("--evidence", type=Path, required=True)
    vox.add_argument("--workers", type=int, default=6)
    vox.add_argument("--limit-gb", type=float, default=2.0)
    acquire_cv = sub.add_parser("common-voice-historical")
    acquire_cv.add_argument("--root", type=Path, required=True)
    acquire_cv.add_argument("--evidence", type=Path, required=True)
    acquire_cv.add_argument("--br-speakers", type=int, default=58)
    acquire_cv.add_argument("--clips-per-speaker", type=int, default=30)
    acquire_cv.add_argument("--min-duration", type=float, default=3.0)
    acquire_cv.add_argument("--limit-gb", type=float, default=7.0)
    regional = sub.add_parser("common-voice-regional")
    regional.add_argument("--root", type=Path, required=True)
    regional.add_argument("--mapping-evidence", type=Path, required=True)
    regional.add_argument("--evidence", type=Path, required=True)
    regional.add_argument("--clips-per-speaker", type=int, default=20)
    regional.add_argument("--min-duration", type=float, default=3.0)
    cv22 = sub.add_parser("common-voice22-regional")
    cv22.add_argument("--root", type=Path, required=True)
    cv22.add_argument("--mapping-file", type=Path, required=True)
    cv22.add_argument("--evidence", type=Path, required=True)
    cv22.add_argument("--clips-per-speaker", type=int, default=20)
    cv22.add_argument("--min-duration", type=float, default=3.0)
    hierarchy = sub.add_parser("common-voice22-hierarchical")
    hierarchy.add_argument("--root", type=Path, required=True)
    hierarchy.add_argument("--evidence", type=Path, required=True)
    hierarchy.add_argument("--pt-speakers", type=int, default=30)
    hierarchy.add_argument("--clips-per-speaker", type=int, default=30)
    cv = sub.add_parser("audit-common-voice")
    cv.add_argument("--metadata", type=Path, required=True)
    cv.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "voxforge":
        result = acquire_voxforge(args.root, args.evidence, args.workers, args.limit_gb)
    elif args.command == "common-voice-historical":
        result = acquire_common_voice(args.root, args.evidence, args.br_speakers,
                                      args.clips_per_speaker, args.min_duration, args.limit_gb)
    elif args.command == "common-voice-regional":
        result = prepare_common_voice_regional(args.root, args.mapping_evidence,
                                               args.evidence, args.clips_per_speaker, args.min_duration)
    elif args.command == "common-voice22-regional":
        result = acquire_common_voice22_regional(args.root, args.mapping_file,
                                                args.evidence, args.clips_per_speaker, args.min_duration)
    elif args.command == "common-voice22-hierarchical":
        result = prepare_common_voice22_hierarchical(args.root, args.evidence,
                                                    args.pt_speakers, args.clips_per_speaker)
    else:
        result = audit_common_voice(args.metadata, args.evidence)
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
