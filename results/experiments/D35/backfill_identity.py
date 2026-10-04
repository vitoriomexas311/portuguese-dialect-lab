"""Audited metadata-only repair for the first D35 record's omitted task identity."""
import hashlib
import json
from pathlib import Path

from ptdialect.benchmark import benchmark_identity
from ptdialect.io import digest, read_jsonl, revision, utcnow, write_json


def main():
    path = Path("results/experiments/D35/D35-train-s42-20261201T183732545323+0000.json")
    manifest = Path(".artifacts/data/benchmark-regional.jsonl")
    before_bytes = path.read_bytes()
    result = json.loads(before_bytes)
    rows = read_jsonl(manifest)
    if result.get("benchmark_identity") is not None:
        raise ValueError("Portable identity is already recorded; do not repeat metadata repair")
    if result["manifest_digest"] != digest(rows):
        raise ValueError("Original complete manifest digest does not match; no backfill is authorized")
    preserved = digest({k: v for k, v in result.items() if k != "benchmark_identity"})
    portable = benchmark_identity(rows)
    result["benchmark_identity"] = portable
    if digest({k: v for k, v in result.items() if k != "benchmark_identity"}) != preserved:
        raise AssertionError("Metadata repair unexpectedly changed original fields")
    write_json(path, result)
    write_json("results/infrastructure/lora-identity-backfill.json", {
        "created_at": utcnow(), "code_commit": revision(), "result": str(path),
        "original_result_sha256": hashlib.sha256(before_bytes).hexdigest(),
        "updated_result_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "original_manifest_digest_verified": digest(rows), "added_field": "benchmark_identity",
        "added_value": portable, "all_original_fields_preserved": True,
        "reason": "D35 standalone writer omitted the portable task identity required for strict cross-method cohort reporting",
        "scope": "Metadata-only derivation from the exact originally recorded manifest; no fitting, audio decode, scores or predictions changed"})
    print("Verified exact original manifest; added portable benchmark identity", portable)


if __name__ == "__main__":
    main()
