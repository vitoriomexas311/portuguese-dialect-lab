"""Auditable local acquisition; raw speech and reference text never enter Git.

Only public VoxForge original-distribution downloads are enabled. Common Voice
metadata can be audited locally, but mirror audio acquisition is deliberately
not implemented while distribution-route terms remain unresolved.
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


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    vox = sub.add_parser("voxforge")
    vox.add_argument("--root", type=Path, required=True)
    vox.add_argument("--evidence", type=Path, required=True)
    vox.add_argument("--workers", type=int, default=6)
    vox.add_argument("--limit-gb", type=float, default=2.0)
    cv = sub.add_parser("audit-common-voice")
    cv.add_argument("--metadata", type=Path, required=True)
    cv.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "voxforge":
        result = acquire_voxforge(args.root, args.evidence, args.workers, args.limit_gb)
    else:
        result = audit_common_voice(args.metadata, args.evidence)
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
