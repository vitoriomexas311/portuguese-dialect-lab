"""Audit local cohort reuse and audio headers without scoring or identity inference.

Public evidence contains aggregate counts only. Detailed account/clip/hash/path
matches remain in a separate local artifact and never include reference text.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import hashlib
import json
import math
from pathlib import Path
import re

from ptdialect.data import load_manifest

COHORTS = {
    "cv17_national_frozen": "benchmark.jsonl",
    "cv17_regional_frozen": "benchmark-regional.jsonl",
    "cv22_broad_regional_frozen": "benchmark-regional22.jsonl",
    "cv22_hierarchy_frozen": "benchmark-hierarchy22.jsonl",
    "domain_mixed_frozen": "benchmark-domain.jsonl",
    "voxforge_external_challenge": "challenge-domain-voxforge.jsonl",
    "cv17_national_raw_pool": "common_voice_17_0/manifest.raw.jsonl",
    "cv17_regional_raw_pool": "common_voice_17_0/manifest.regional.raw.jsonl",
    "cv22_broad_regional_raw_pool": "common_voice_22_0/manifest.regional_broad.raw.jsonl",
    "cv22_fine_regional_raw_pool": "common_voice_22_0/manifest.regional_fine.raw.jsonl",
    "cv22_hierarchy_raw_pool": "common_voice_22_0/manifest.hierarchical_mixed.raw.jsonl",
    "covost_translation_challenge": "covost2/manifest.translation-test.jsonl",
}
# CoVoST's acquisition owner confirmed its suffix is the unchanged original
# Common Voice client_id, joined to historical CV4 and CV17 metadata. No VoxForge
# or arbitrary new prefix is normalized into this account-key namespace.
KNOWN_CLIENT_PREFIX_DATASETS = {
    "commonvoice17": {"common-voice-17-pt"},
    "commonvoice22": {"common-voice-22-pt"},
    "commonvoice": {"common-voice-17-pt", "common-voice-22-pt"},
    "covost2": {"covost2-pt-en"},
}
CLIENT_ID = re.compile(r"[0-9a-f]{128}")
CLIP_ID = re.compile(r"common_voice_pt_[0-9]+")


def normalized_common_voice_client(row: dict) -> str | None:
    """Return an unchanged known source account key; never infer a person ID."""
    prefix, separator, suffix = str(row.get("speaker_id", "")).partition(":")
    if (separator and row.get("dataset") in KNOWN_CLIENT_PREFIX_DATASETS.get(prefix, set())
            and CLIENT_ID.fullmatch(suffix)):
        return suffix
    return None


def normalized_common_voice_clip(row: dict) -> str | None:
    if normalized_common_voice_client(row) is None:
        return None
    match = CLIP_ID.search(str(row.get("id", "")))
    if match is None:
        match = CLIP_ID.search(Path(row["path"]).name)
    return match.group(0) if match else None


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    part.replace(path)


def audit_cohorts(root: Path, evidence: Path, private_details: Path) -> dict:
    """Read manifests/audio only; write aggregate audit and private match details.

    Original benchmark/cohort files and all speech bytes remain unchanged.
    Header checks use soundfile.info, not waveform recognition or biometrics.
    """
    root = root.resolve()
    outputs = {evidence.resolve(), private_details.resolve()}
    if len(outputs) != 2:
        raise ValueError("Aggregate evidence and private detail paths must differ")
    if outputs & {(root / relative).resolve() for relative in COHORTS.values()}:
        raise ValueError("Audit output may not overwrite an input cohort manifest")
    import soundfile as sf

    cohorts, absent = {}, []
    snapshots = {}
    for name, relative in COHORTS.items():
        path = root / relative
        if not path.exists():
            absent.append(name); continue
        snapshots[str(path)] = _hash_file(path)
        cohorts[name] = load_manifest(path)
    if "covost_translation_challenge" not in cohorts:
        raise ValueError("CoVoST challenge manifest is required for the requested exclusion audit")
    if any(name not in cohorts for name in ("cv17_national_frozen", "cv17_regional_frozen", "cv22_broad_regional_frozen", "cv22_hierarchy_frozen", "domain_mixed_frozen")):
        raise ValueError("A required frozen detection cohort is missing")

    path_info, private_errors = {}, []
    paths = sorted({Path(row["path"]).resolve() for rows in cohorts.values() for row in rows})
    if outputs & set(paths):
        raise ValueError("Audit output may not overwrite input audio")
    for index, path in enumerate(paths, 1):
        info = {"exists": path.is_file()}
        if path.is_file():
            try:
                info["sha256"] = _hash_file(path)
                header = sf.info(str(path))
                info.update({"duration": header.duration, "sample_rate": header.samplerate,
                             "channels": header.channels, "frames": header.frames,
                             "format": header.format, "subtype": header.subtype})
                if header.duration <= 0 or header.frames <= 0:
                    info["error"] = "nonpositive decoded header duration/frames"
            except Exception as error:
                info["error"] = f"{type(error).__name__}: {error}"
        else:
            info["error"] = "missing audio path"
        path_info[str(path)] = info
        if info.get("error"):
            private_errors.append({"path": str(path), "error": info["error"]})
        if index % 500 == 0:
            print(json.dumps({"audio_headers_checked": index, "unique_paths": len(paths)}), flush=True)

    sets, counts, hash_groups, clip_groups = {}, {}, defaultdict(list), defaultdict(list)
    cohort_split_sets = {}
    private_record_issues = []
    for name, rows in cohorts.items():
        identity = {"record_ids": set(), "clip_ids": set(), "audio_hashes": set(), "cv_clients": set()}
        issues = Counter()
        per_split = defaultdict(lambda: {"record_ids": set(), "clip_ids": set(), "audio_hashes": set(), "cv_clients": set()})
        for row in rows:
            path = str(Path(row["path"]).resolve())
            header = path_info[path]
            client = normalized_common_voice_client(row)
            clip = normalized_common_voice_clip(row)
            values = {"record_ids": row["id"], "clip_ids": clip,
                      "audio_hashes": header.get("sha256"), "cv_clients": client}
            for key, value in values.items():
                if value is not None:
                    identity[key].add(value); per_split[row["split"]][key].add(value)
            row_issues = []
            if not header["exists"]:
                row_issues.append("missing_path")
            if header.get("error"):
                row_issues.append("header_error")
            supplied_hash = row.get("audio_sha256")
            if supplied_hash and supplied_hash != header.get("sha256"):
                row_issues.append("declared_audio_hash_mismatch")
            supplied_seconds = float(row["duration"])
            if not math.isfinite(supplied_seconds) or supplied_seconds <= 0:
                row_issues.append("invalid_supplied_duration")
            elif "duration" in header and abs(supplied_seconds - header["duration"]) > max(0.1, 0.02 * supplied_seconds):
                row_issues.append("duration_difference_exceeds_tolerance")
            if str(row.get("speaker_id", "")).partition(":")[0] in KNOWN_CLIENT_PREFIX_DATASETS and client is None:
                row_issues.append("unrecognized_known_cv_account_format")
            issues.update(row_issues)
            record_ref = {"cohort": name, "id": row["id"], "path": path,
                          "label": row["label"], "split": row["split"],
                          "cv_client": client, "clip_id": clip,
                          "actual_sha256": header.get("sha256"),
                          "supplied_duration": supplied_seconds,
                          "header_duration": header.get("duration")}
            if row_issues:
                private_record_issues.append({**record_ref, "issues": row_issues})
            if header.get("sha256"):
                hash_groups[header["sha256"]].append(record_ref)
            if clip:
                clip_groups[clip].append(record_ref)
        split_overlap = []
        for left, right in combinations(sorted(per_split), 2):
            if left == "exploratory" or right == "exploratory":
                continue
            split_overlap.append({"left": left, "right": right,
                                  **{key: len(per_split[left][key] & per_split[right][key]) for key in identity}})
        counts[name] = {"records": len(rows),
                        "unique_record_ids": len(identity["record_ids"]),
                        "unique_common_voice_clip_ids": len(identity["clip_ids"]),
                        "unique_actual_audio_hashes": len(identity["audio_hashes"]),
                        "known_common_voice_accounts": len(identity["cv_clients"]),
                        "source_group_keys": len({r["speaker_id"] for r in rows}),
                        "split_counts": dict(Counter(r["split"] for r in rows)),
                        "quality_issue_counts": dict(issues), "within_cohort_split_overlap": split_overlap}
        sets[name] = identity
        cohort_split_sets[name] = per_split

    pairwise = []
    for left, right in combinations(cohorts, 2):
        overlaps = {key: len(sets[left][key] & sets[right][key]) for key in sets[left]}
        if any(overlaps.values()):
            cells = []
            for left_split, left_sets in cohort_split_sets[left].items():
                for right_split, right_sets in cohort_split_sets[right].items():
                    cell = {key: len(left_sets[key] & right_sets[key]) for key in overlaps}
                    if any(cell.values()):
                        cells.append({"left_split": left_split, "right_split": right_split, **cell})
            pairwise.append({"left": left, "right": right, **overlaps,
                             "nonzero_split_overlap_cells": cells})

    # Strong exclusion target includes frozen detection manifests AND their raw
    # candidate pools, including the newly acquired CV22 PT hierarchy cohort.
    detection_names = [name for name in cohorts if name != "covost_translation_challenge"]
    union = {key: set().union(*(sets[name][key] for name in detection_names)) for key in sets["covost_translation_challenge"]}
    covost = cohorts["covost_translation_challenge"]
    covost_conflicts = []
    for row in covost:
        fingerprint = path_info[str(Path(row["path"]).resolve())].get("sha256")
        client, clip = normalized_common_voice_client(row), normalized_common_voice_clip(row)
        reasons = []
        if row["id"] in union["record_ids"]: reasons.append("exact_record_id")
        if clip and clip in union["clip_ids"]: reasons.append("original_common_voice_clip_id")
        if fingerprint and fingerprint in union["audio_hashes"]: reasons.append("exact_audio_hash")
        if client and client in union["cv_clients"]: reasons.append("normalized_common_voice_account")
        if reasons:
            matched = [name for name in detection_names if
                       (client and client in sets[name]["cv_clients"]) or
                       (clip and clip in sets[name]["clip_ids"]) or
                       (fingerprint and fingerprint in sets[name]["audio_hashes"])]
            covost_conflicts.append({"id": row["id"], "path": row["path"], "cv_client": client,
                                    "clip_id": clip, "actual_sha256": fingerprint,
                                    "reasons": reasons, "detection_cohorts": matched})
    covost_counts = {key: len(sets["covost_translation_challenge"][key] & union[key]) for key in union}
    cv_normalization_complete = all(normalized_common_voice_client(row) is not None for row in covost)
    manifest_unchanged = all(_hash_file(Path(path)) == value for path, value in snapshots.items())
    if not manifest_unchanged:
        raise ValueError("A cohort manifest changed during the audit; rerun on stable snapshots")
    quality_issues = sum(sum(item["quality_issue_counts"].values()) for item in counts.values())
    integrity_groups = {
        "actual_audio_hash_groups_with_multiple_normalized_cv_accounts": sum(
            len({row["cv_client"] for row in group if row["cv_client"]}) > 1 for group in hash_groups.values()),
        "common_voice_clip_ids_with_multiple_actual_audio_hashes": sum(
            len({row["actual_sha256"] for row in group if row["actual_sha256"]}) > 1 for group in clip_groups.values()),
        "same_audio_with_multiple_label_strings_across_cohorts": sum(
            len({row["label"] for row in group}) > 1 for group in hash_groups.values()),
    }
    result = {
        "protocol": "cohort-overlap-audit-v1", "cohorts": counts,
        "optional_cohorts_not_present": absent,
        "audio_header_summary": {"unique_paths": len(paths),
                                 "unique_actual_audio_hashes": len(hash_groups),
                                 "readable_headers": sum("duration" in info for info in path_info.values()),
                                 "sample_rates": dict(Counter(str(info.get("sample_rate", "unavailable")) for info in path_info.values())),
                                 "channels": dict(Counter(str(info.get("channels", "unavailable")) for info in path_info.values())),
                                 "formats": dict(Counter(str(info.get("format", "unavailable")) for info in path_info.values())),
                                 "duration_tolerance": "max(0.1 seconds, 2% of supplied duration)"},
        "nonzero_pairwise_overlap_counts": pairwise,
        "exact_audio_consistency_group_counts": integrity_groups,
        "covost_exclusion_check": {"detection_cohorts_compared": len(detection_names),
                                    "includes_cv22_new_pt_hierarchy_raw_and_frozen": True,
                                    "challenge_records": len(covost),
                                    "overlap_counts": covost_counts,
                                    "affected_challenge_records": len(covost_conflicts),
                                    "known_account_normalization_complete": cv_normalization_complete,
                                    "zero_overlap_verified": not any(covost_counts.values()) and cv_normalization_complete,
                                    "rebuild_required_before_testing": bool(covost_conflicts)},
        "all_input_manifests_unchanged": manifest_unchanged,
        "quality_issue_occurrences_across_cohorts": quality_issues,
        "privacy": "Aggregate counts only. Detailed record/account/clip/path/hash matches are a separate local artifact; no reference text or real-world identity inference.",
        "interpretation": "Overlapping Common Voice releases and label schemes are related benchmarks, not independent confirmations. Different labels across coarse/fine tasks can be intentional. Exact byte hashes and source account keys do not establish biological speaker identities.",
    }
    _write(private_details.resolve(), {"input_snapshot_hashes": snapshots,
            "header_errors": private_errors, "record_quality_issues": private_record_issues,
            "covost_conflicts": covost_conflicts,
            "audio_hash_groups_with_multiple_cv_accounts": [group for group in hash_groups.values() if len({row["cv_client"] for row in group if row["cv_client"]}) > 1],
            "clip_ids_with_multiple_audio_hashes": [group for group in clip_groups.values() if len({row["actual_sha256"] for row in group if row["actual_sha256"]}) > 1]})
    _write(evidence.resolve(), result)
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--private-details", type=Path, required=True)
    args = parser.parse_args(argv)
    result = audit_cohorts(args.root, args.evidence, args.private_details)
    print(json.dumps({"covost_exclusion_check": result["covost_exclusion_check"],
                      "quality_issue_occurrences": result["quality_issue_occurrences_across_cohorts"],
                      "manifests_unchanged": result["all_input_manifests_unchanged"]}, indent=2))


if __name__ == "__main__":
    main()
