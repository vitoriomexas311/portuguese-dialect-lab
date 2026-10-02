"""Prepare a preregistered two-source training cohort from local cached audio.

This module never downloads data, changes the frozen CV17 benchmark, trains a
model, inspects predictions, or infers cross-corpus real-world speaker identity.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from ptdialect.data import load_manifest

PROTOCOL = "domain-cohort-v1"
SEED = 42
TRAIN_ACCOUNTS = {"pt-BR": 12, "pt-PT": 3}
CLIP_CAP = 10
MIN_SECONDS = 3.0


def _hash_order(value: str) -> str:
    return hashlib.sha256(f"{SEED}:{value}".encode()).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _save_once(path: Path, payload: bytes) -> None:
    """Allow an identical rerun; never silently replace a different cohort."""
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Refusing to replace an existing different cohort: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_bytes(payload)
    temporary.replace(path)


def _jsonl(records: list[dict]) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in records).encode()


def _counts(records: list[dict]) -> dict:
    return {
        "records": len(records),
        "speakers": len({row["speaker_id"] for row in records}),
        "by_label": {
            label: {"clips": sum(row["label"] == label for row in records),
                    "speakers": len({row["speaker_id"] for row in records if row["label"] == label})}
            for label in sorted({row["label"] for row in records})
        },
    }


def prepare_domain_cohort(benchmark: Path, voxforge: Path, output: Path,
                          challenge: Path, evidence: Path) -> dict:
    """Copy all frozen CV rows unchanged, append Vox training, reserve challenge.

    Selection is fixed before any domain experiment: eligible accounts have at
    least one >=3-second clip; choose SHA256(seed42:account) order independently
    within each supplied variety. Never select training accounts by model score.
    """
    benchmark, voxforge, output, challenge, evidence = (
        path.resolve() for path in (benchmark, voxforge, output, challenge, evidence))
    if len({benchmark, voxforge, output, challenge, evidence}) != 5:
        raise ValueError("Input and output paths must all be distinct")
    before_bytes = benchmark.read_bytes()
    before_hash = hashlib.sha256(before_bytes).hexdigest()
    cv_rows = load_manifest(benchmark)
    vox_rows = load_manifest(voxforge)
    if {row["dataset"] for row in cv_rows} != {"common-voice-17-pt"}:
        raise ValueError("Expected the frozen CV17-only benchmark")
    if not {"train", "dev", "test"}.issubset({row["split"] for row in cv_rows}):
        raise ValueError("Frozen benchmark must retain train/dev/test partitions")
    if {row["dataset"] for row in vox_rows} != {"voxforge-pt"}:
        raise ValueError("Expected the audited original VoxForge Portuguese source")
    if {row["label"] for row in cv_rows + vox_rows} != set(TRAIN_ACCOUNTS):
        raise ValueError("Only explicit pt-BR and pt-PT source labels are permitted")
    if any(not Path(row["path"]).is_file() for row in cv_rows + vox_rows):
        raise ValueError("An input audio file is missing")
    if any(not str(row.get("license", "")).startswith("GPL-") for row in vox_rows):
        raise ValueError("VoxForge source requires an explicit audited GPL license version")

    # These are account/group keys, not verified identities. Joining across
    # corpus namespaces would invent a person-identity claim and is not done.
    account_labels = defaultdict(set)
    grouped = defaultdict(list)
    for row in vox_rows:
        account_labels[row["speaker_id"]].add(row["label"])
        if float(row["duration"]) >= MIN_SECONDS:
            grouped[(row["label"], row["speaker_id"])].append(row)
    if any(len(labels) != 1 for labels in account_labels.values()):
        raise ValueError("Conflicting VoxForge account labels require source review")
    chosen = {}
    for label, number in TRAIN_ACCOUNTS.items():
        eligible = sorted((speaker for candidate, speaker in grouped if candidate == label), key=_hash_order)
        if len(eligible) < number:
            raise ValueError(f"Insufficient eligible {label} accounts: {len(eligible)} < {number}")
        chosen[label] = set(eligible[:number])

    cv_hashes = {row.get("audio_sha256") or _sha256(Path(row["path"])) for row in cv_rows}
    train_rows, challenge_candidates = [], []
    excluded = Counter()
    # Select bounded training clips first. Exact recording equality with any
    # frozen CV example is excluded without using its reference label or score.
    for (label, speaker), rows in sorted(grouped.items()):
        if speaker not in chosen[label]:
            challenge_candidates.append(((label, speaker), rows))
            continue
        accepted = []
        account_hashes = set()
        for original in sorted(rows, key=lambda row: _hash_order(row["id"])):
            fingerprint = original.get("audio_sha256") or _sha256(Path(original["path"]))
            if fingerprint in cv_hashes:
                excluded["vox_train_exact_audio_overlap_with_cv"] += 1
                continue
            if fingerprint in account_hashes:
                excluded["vox_train_duplicate_within_account"] += 1
                continue
            row = dict(original)
            row.update({"split": "train", "cohort_role": "domain_train",
                        "cohort_protocol": PROTOCOL, "domain": "voxforge"})
            accepted.append(row); account_hashes.add(fingerprint)
            if len(accepted) == CLIP_CAP:
                break
        if not accepted:
            raise ValueError("A selected training account has no eligible nonduplicate audio; revise protocol explicitly")
        train_rows.extend(accepted)

    reserved_hashes = cv_hashes | {row.get("audio_sha256") or _sha256(Path(row["path"])) for row in train_rows}
    challenge_rows = []
    for (label, speaker), rows in sorted(challenge_candidates):
        accepted = []
        account_hashes = set()
        for original in sorted(rows, key=lambda row: _hash_order(row["id"])):
            fingerprint = original.get("audio_sha256") or _sha256(Path(original["path"]))
            if fingerprint in reserved_hashes:
                excluded["vox_challenge_exact_audio_overlap_with_cv_or_vox_train"] += 1
                continue
            if fingerprint in account_hashes:
                excluded["vox_challenge_duplicate_within_account"] += 1
                continue
            row = dict(original)
            row.update({"split": "test", "cohort_role": "external_challenge_only",
                        "cohort_protocol": PROTOCOL, "domain": "voxforge"})
            accepted.append(row); account_hashes.add(fingerprint)
            if len(accepted) == CLIP_CAP:
                break
        challenge_rows.extend(accepted)
    train_rows.sort(key=lambda row: row["id"])
    challenge_rows.sort(key=lambda row: row["id"])
    train_speakers = {row["speaker_id"] for row in train_rows}
    challenge_speakers = {row["speaker_id"] for row in challenge_rows}
    if train_speakers & challenge_speakers:
        raise ValueError("A VoxForge contributor occurs in training and challenge")
    cv_ids = {row["id"] for row in cv_rows}
    if cv_ids & {row["id"] for row in train_rows + challenge_rows}:
        raise ValueError("Record IDs overlap across source namespaces")
    expected_train = {label: len({row["speaker_id"] for row in train_rows if row["label"] == label}) for label in TRAIN_ACCOUNTS}
    if expected_train != TRAIN_ACCOUNTS:
        raise ValueError("Selected training-account counts differ from the preregistered design")

    # Original JSON bytes remain the output prefix; no reserialization of a CV
    # row can silently change its fields, precision, label, path or partition.
    cv_prefix = before_bytes if before_bytes.endswith(b"\n") else before_bytes + b"\n"
    _save_once(output, cv_prefix + _jsonl(train_rows))
    _save_once(challenge, _jsonl(challenge_rows))
    combined = load_manifest(output)
    if combined[:len(cv_rows)] != cv_rows or benchmark.read_bytes() != before_bytes:
        raise ValueError("Frozen CV records or input bytes changed")
    if {row["id"] for row in combined} != cv_ids | {row["id"] for row in train_rows}:
        raise ValueError("Domain training manifest contains unexpected or missing records")
    if any(row.get("cohort_role") == "external_challenge_only" for row in combined):
        raise ValueError("External challenge leaked into the domain training manifest")
    result = {
        "protocol": PROTOCOL, "prepared_utc": datetime.now(timezone.utc).isoformat(),
        "selection": {"seed": SEED, "training_accounts_per_label": TRAIN_ACCOUNTS,
                      "minimum_seconds": MIN_SECONDS, "clips_per_account_cap": CLIP_CAP,
                      "ordering": "ascending SHA256('42:' + supplied account key), then SHA256('42:' + record ID)",
                      "scope": "Only source labels and input metadata used. No model fitting, predictions or challenge scoring."},
        "baseline": {"path": str(benchmark), "sha256_before": before_hash,
                     "sha256_after": _sha256(benchmark), "records": len(cv_rows),
                     "split_counts": dict(Counter(row["split"] for row in cv_rows)),
                     "preserved_records_and_splits": True, "preserved_original_bytes": True},
        "domain_manifest": {"path": str(output), "sha256": _sha256(output),
                            "records": len(combined), "vox_training_counts": _counts(train_rows),
                            "train_source_label_counts": [
                                {"dataset": dataset, "label": label,
                                 "clips": sum(row["split"] == "train" and row["dataset"] == dataset and row["label"] == label for row in combined),
                                 "speakers": len({row["speaker_id"] for row in combined if row["split"] == "train" and row["dataset"] == dataset and row["label"] == label})}
                                for dataset in sorted({row["dataset"] for row in combined}) for label in sorted(TRAIN_ACCOUNTS)]},
        "challenge_manifest": {"path": str(challenge), "sha256": _sha256(challenge),
                               "counts_only": _counts(challenge_rows),
                               "never_in_domain_training_manifest": True,
                               "used_for_fit_or_selection": False},
        "overlap_exclusions": dict(excluded),
        "verified": {"vox_train_and_challenge_account_disjoint": True,
                     "all_original_cv_dev_test_unchanged": True,
                     "all_selected_audio_exists": True},
        "license_track": "Mixed CC0 historical Common Voice and GPL original VoxForge research data; no MIT claim for corpus-derived weights.",
        "identity_limit": "VoxForge and Common Voice account namespaces do not verify that different accounts correspond to different real people. No cross-corpus identity linking was attempted.",
        "sampling_requirement": "The experiment runner must confirm both training domains still occur in each label after any balanced subset selection. This cohort does not establish that every downstream sample retains source coverage.",
    }
    evidence.parent.mkdir(parents=True, exist_ok=True)
    evidence.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("benchmark", "voxforge", "output", "challenge", "evidence"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    result = prepare_domain_cohort(args.benchmark, args.voxforge, args.output, args.challenge, args.evidence)
    # Aggregates only: no challenge transcripts, per-record labels or IDs.
    print(json.dumps({"domain_records": result["domain_manifest"]["records"],
                      "vox_training_counts": result["domain_manifest"]["vox_training_counts"],
                      "challenge_counts": result["challenge_manifest"]["counts_only"],
                      "cv_unchanged": result["baseline"]["preserved_records_and_splits"]}, indent=2))


if __name__ == "__main__":
    main()
