"""Speaker/session isolation, explicit eligibility, and frozen benchmark preparation."""
from __future__ import annotations

import collections
import random
from pathlib import Path

from .io import digest, read_jsonl, revision, utcnow, write_json, write_jsonl


class DataError(ValueError):
    pass


def benchmark_identity(records):
    """Portable task identity, independent of paths and machine hypotheses."""
    fields = ("id", "dataset", "source_revision", "speaker_id", "recording_id", "label",
              "label_level", "label_provenance", "duration", "audio_sha256", "split", "sentence_id")
    canonical = [dict({key: r.get(key) for key in fields}, reference_text_digest=digest(r.get("text"))) for r in records]
    return digest(sorted(canonical, key=lambda r: r["id"]))


def connected_groups(records):
    parent = list(range(len(records)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    seen = {}
    for i, r in enumerate(records):
        for field in ("speaker_id", "recording_id", "audio_sha256"):
            value = r.get(field)
            if not value and field in ("speaker_id", "recording_id"):
                raise DataError(f"Missing {field}: {r.get('id')}")
            if value:
                key = (field, value)
                if key in seen:
                    parent[find(i)] = find(seen[key])
                else:
                    seen[key] = i
    groups = collections.defaultdict(list)
    for i, r in enumerate(records):
        groups[find(i)].append(r)
    return list(groups.values())


def validate_isolation(records):
    ids = [r["id"] for r in records]
    if len(ids) != len(set(ids)):
        raise DataError("Duplicate record IDs")
    for group in connected_groups(records):
        splits = {r.get("split") for r in group}
        if len(splits) != 1:
            raise DataError(f"Speaker/session/audio leakage across splits: {sorted(str(x) for x in splits)}")
    if any(r.get("split") not in {"train", "dev", "test", "exploratory"} for r in records):
        raise DataError("Unknown split")
    return True


def summary(records):
    result = {}
    for label in sorted({r["label"] for r in records}):
        rows = [r for r in records if r["label"] == label]
        parts = {}
        for split in ("train", "dev", "test", "exploratory"):
            rr = [r for r in rows if r.get("split") == split]
            parts[split] = {
                "clips": len(rr), "speakers": len({r["speaker_id"] for r in rr}),
                "minutes": sum(min(float(r["duration"]), 10.0) for r in rr) / 60,
            }
        speakers = len({r["speaker_id"] for r in rows})
        minutes = sum(min(float(r["duration"]), 10.0) for r in rows) / 60
        provenance = sorted({r.get("label_provenance", "unknown") for r in rows})
        proxy = any(not x.strip() or "proxy" in x.lower() or x == "unknown" for x in provenance)
        eligible = speakers >= 20 and minutes >= 10 and all(parts[s]["speakers"] >= 5 for s in ("dev", "test")) and not proxy
        sources = sorted({str(r.get("source", r["dataset"])) for r in rows})
        result[label] = {
            "status": "eligible_unmeasured" if eligible else "exploratory", "primary_eligible": eligible,
            "level": sorted({r.get("label_level", "unspecified") for r in rows}),
            "speakers": speakers, "minutes_10s_condition": minutes, "splits": parts,
            "label_provenance": provenance, "sources": sources,
            "cross_source_corrobated": len(sources) >= 2,
        }
    return result


def prepare_manifest(source, output, labels=None, seed=42, per_speaker=20, max_per_label=600,
                     evidence="results/data/benchmark.json"):
    rows = read_jsonl(source)
    rejected = collections.Counter()
    valid = []
    for r in rows:
        if labels and r.get("label") not in labels:
            rejected["not_selected_label"] += 1
        elif not r.get("label") or not r.get("speaker_id") or not r.get("recording_id"):
            rejected["missing_identity_or_label"] += 1
        elif not r.get("label_provenance"):
            rejected["missing_label_provenance"] += 1
        elif float(r.get("duration", 0)) < 3:
            rejected["less_than_3_seconds"] += 1
        elif not Path(r.get("path", "")).is_file():
            rejected["audio_unavailable"] += 1
        else:
            valid.append(dict(r))
    # Stable cap before splitting: labels are annotation metadata, never inferred.
    rng = random.Random(seed)
    rng.shuffle(valid)
    counts = collections.Counter()
    capped = []
    for r in valid:
        if counts[(r["label"], r["speaker_id"])] < per_speaker:
            capped.append(r)
            counts[(r["label"], r["speaker_id"])] += 1
    groups_by_label = collections.defaultdict(list)
    for g in connected_groups(capped):
        ll = {r["label"] for r in g}
        if len(ll) != 1:
            rejected["inconsistent_group_labels"] += len(g)
            continue
        groups_by_label[next(iter(ll))].append(g)
    selected = []
    for label, groups in sorted(groups_by_label.items()):
        rng.shuffle(groups)
        n = len(groups)
        if n >= 20:
            ndev = ntest = max(5, round(n * .2))
        elif n >= 6:
            ndev = ntest = max(2, round(n * .2))
        else:
            for g in groups:
                selected.extend(dict(r, split="exploratory") for r in g)
            continue
        for j, g in enumerate(groups):
            split = "dev" if j < ndev else "test" if j < ndev + ntest else "train"
            selected.extend(dict(r, split=split) for r in g)
    # Round-robin cap preserves available speakers within each partition.
    final = []
    for label in sorted({r["label"] for r in selected}):
        buckets = collections.defaultdict(list)
        for r in selected:
            if r["label"] == label:
                buckets[r["speaker_id"]].append(r)
        speakers = sorted(buckets)
        rng.shuffle(speakers)
        kept = 0
        while kept < max_per_label and any(buckets.values()):
            for speaker in speakers:
                if buckets[speaker] and kept < max_per_label:
                    final.append(buckets[speaker].pop())
                    kept += 1
    final.sort(key=lambda r: r["id"])
    validate_isolation(final)
    write_jsonl(output, final)
    report = {
        "created_at": utcnow(), "code_commit": revision(), "source_manifest_digest": digest(rows),
        "manifest_digest": digest(final), "seed": seed, "per_speaker_cap": per_speaker,
        "per_label_cap": max_per_label, "rejected": dict(rejected), "labels": summary(final),
        "limitations": ["Anonymous contributor IDs are used as supplied; no speaker re-identification is attempted.",
                        "Cross-dataset speaker identity cannot be guaranteed; unresolved sources require separate evaluation.",
                        "Research labels are speaker self-report or corpus annotations, not independent linguistic adjudication."],
    }
    report["primary_label_count"] = sum(v["primary_eligible"] for v in report["labels"].values())
    write_json(evidence, report)
    return report


def balanced_subset(records, per_label, seed=42):
    """Speaker round-robin sample; never decide sampling from model performance."""
    rng = random.Random(seed)
    result = []
    for label in sorted({r["label"] for r in records}):
        buckets = collections.defaultdict(list)
        for r in records:
            if r["label"] == label:
                buckets[r["speaker_id"]].append(r)
        speakers = sorted(buckets)
        rng.shuffle(speakers)
        for b in buckets.values():
            rng.shuffle(b)
        count = 0
        while count < per_label and any(buckets.values()):
            for speaker in speakers:
                if buckets[speaker] and count < per_label:
                    result.append(buckets[speaker].pop())
                    count += 1
    return result
