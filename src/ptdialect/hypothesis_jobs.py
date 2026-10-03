"""Bounded inference requests and reference-preserving hypothesis merges."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .benchmark import balanced_subset, benchmark_identity, summary, validate_isolation
from .io import digest, read_jsonl, write_jsonl


def prepare(manifest, output, allow_exploratory=False):
    rows = read_jsonl(manifest)
    validate_isolation(rows)
    info = summary(rows)
    labels = sorted(k for k, v in info.items() if v["primary_eligible"])
    if allow_exploratory:
        labels = sorted(k for k, v in info.items() if v["splits"]["train"]["speakers"] >= 2 and v["splits"]["dev"]["speakers"] >= 2)
    if len(labels) < 2:
        raise ValueError("At least two supported labels needed for the selected track")
    train = balanced_subset([r for r in rows if r["split"] == "train" and r["label"] in labels], 150, 42)
    dev = balanced_subset([r for r in rows if r["split"] == "dev" and r["label"] in labels], 50, 42)
    chosen = train + dev
    write_jsonl(output, chosen)
    return {"records": len(chosen), "test_records": 0, "request_digest": digest([r["id"] for r in chosen]),
            "note": "Only the fixed screening training pool and development clips; no sealed test request."}


def merge(manifest, hypotheses, output, kind):
    if kind not in {"asr_text", "phones"}:
        raise ValueError("Unknown hypothesis kind")
    rows, predicted = read_jsonl(manifest), read_jsonl(hypotheses)
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows) or len({r["id"] for r in predicted}) != len(predicted):
        raise ValueError("Duplicate manifest/hypothesis IDs")
    if not {r["id"] for r in predicted} <= by_id.keys():
        raise ValueError("Hypotheses contain records outside the base manifest")
    for r in predicted:
        original = by_id[r["id"]]
        if r.get("audio_sha256") != original.get("audio_sha256") or float(r["duration"]) != float(original["duration"]):
            raise ValueError("Hypothesis input audio differs from the canonical record")
        if not isinstance(r.get(kind), str) or not isinstance(r.get(kind + "_provenance"), dict):
            raise ValueError("Missing real machine hypothesis/provenance")
    predictions = {r["id"]: r for r in predicted}
    enriched = []
    for original in rows:
        row = dict(original)
        if row["id"] in predictions:
            for field in (kind, kind + "_provenance"):
                row[field] = predictions[row["id"]][field]
        enriched.append(row)
    if benchmark_identity(enriched) != benchmark_identity(rows):
        raise ValueError("Hypothesis merge changed benchmark truth/splits/audio")
    write_jsonl(output, enriched)
    return {"total_records": len(rows), "updated_records": len(predicted), "benchmark_identity": benchmark_identity(rows),
            "empty_machine_hypotheses": sum(not r[kind].strip() for r in predicted)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("manifest"); prep.add_argument("output")
    prep.add_argument("--allow-exploratory", action="store_true")
    join = commands.add_parser("merge")
    join.add_argument("manifest"); join.add_argument("hypotheses"); join.add_argument("output")
    join.add_argument("--kind", choices=("asr_text", "phones"), required=True)
    args = vars(parser.parse_args()); action = args.pop("action")
    print(json.dumps(prepare(**args) if action == "prepare" else merge(**args), indent=2))


if __name__ == "__main__":
    main()
