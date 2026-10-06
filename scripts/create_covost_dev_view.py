"""Custodian-only byte-preserving dev view; no speech inference or quality analysis."""
import hashlib
import json
from pathlib import Path

from ptdialect.benchmark import benchmark_identity, validate_isolation
from ptdialect.io import digest, revision, utcnow, write_json

EXPECTED_STUDY_SHA = "c09669e3ae8e68059058d89d86b2ad8a81266f7def761fd4e1b8c26ceecdaf0c"


def main():
    source = Path(".artifacts/data/covost2/manifest.translation-study.jsonl")
    destination = source.with_name("manifest.translation-dev.jsonl")
    body = source.read_bytes()
    if hashlib.sha256(body).hexdigest() != EXPECTED_STUDY_SHA:
        raise ValueError("Canonical study manifest differs from its frozen source hash")
    selected = [line for line in body.splitlines(keepends=True) if json.loads(line)["split"] == "dev"]
    view = b"".join(selected)
    rows = [json.loads(line) for line in selected]
    if len(rows) != 50 or len({r["speaker_id"] for r in rows}) != 50:
        raise ValueError("Expected exactly fifty development contributors")
    if any(r["split"] != "dev" or r["original_official_split"] != "test" for r in rows):
        raise ValueError("Development view changed original official split provenance")
    validate_isolation(rows)
    if destination.exists() and destination.read_bytes() != view:
        raise FileExistsError("Existing dev-only view differs; do not replace it")
    destination.write_bytes(view)
    assert source.read_bytes() == body
    write_json("results/data/covost-dev-view.json", {
        "created_at": utcnow(), "code_commit": revision(), "status": "prepared",
        "source_sha256": EXPECTED_STUDY_SHA, "dev_view_sha256": hashlib.sha256(view).hexdigest(),
        "path": str(destination), "records": 50, "contributor_groups": 50,
        "audio_seconds": sum(r["duration"] for r in rows),
        "benchmark_identity": benchmark_identity(rows), "record_id_order_digest": digest([r["id"] for r in rows]),
        "original_row_bytes_preserved": True, "canonical_study_unchanged": True,
        "scope": "Metadata-only custodian filtering by the preassigned study split, without model inference or analysis of sealed-test reference contents. Development workers receive only these fifty rows."})
    print("Prepared fifty-contributor dev-only view; canonical study bytes unchanged")


if __name__ == "__main__":
    main()
