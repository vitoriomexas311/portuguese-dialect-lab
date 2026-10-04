"""Paired speaker bootstrap for saved, reference-backed downstream predictions.

Only anonymous counts, differences and intervals are written publicly. This
does not run models or select recipes using sealed-test results.
"""
from __future__ import annotations

import argparse
import collections
from pathlib import Path

import numpy as np

from .asr_study import asr_metrics
from .downstream import score_predictions
from .io import digest, read_jsonl, utcnow, write_json


def align(a, b):
    def indexed(rows):
        result = {r["id"]: r for r in rows}
        if len(result) != len(rows):
            raise ValueError("Duplicate prediction IDs")
        return result
    left, right = indexed(a), indexed(b)
    if not left or set(left) != set(right):
        raise ValueError("Paired comparisons require the same nonempty clip cohort")
    fields = ("speaker_id", "label", "reference_pt", "reference_en", "english_provenance")
    for key in left:
        if any(left[key].get(field) != right[key].get(field) for field in fields):
            raise ValueError("Reference, speaker, label or provenance differs between paired runs")
    ids = sorted(left)
    return [left[k] for k in ids], [right[k] for k in ids]


def values(rows):
    out = {}
    asr = asr_metrics(rows)
    if asr["status"] == "measured":
        out["speaker_label_macro_wer"] = asr["speaker_then_label_macro_normalized_wer"]
    human = all(r.get("english_provenance") and r.get("reference_en") for r in rows)
    translation = score_predictions(rows, english_references_human=human)["translation"]
    if "chrf_plus_plus" in translation:
        out.update(chrf_plus_plus=translation["chrf_plus_plus"], sacrebleu=translation["sacrebleu"])
    return out


def compare(a, b, *, resamples=1000, seed=42):
    if resamples < 1:
        raise ValueError("At least one bootstrap resample is required")
    a, b = align(a, b)
    va, vb = values(a), values(b)
    common = sorted(set(va) & set(vb))
    if not common:
        raise ValueError("No common reference-backed metric")
    speakers = collections.defaultdict(list)
    for index, row in enumerate(a):
        speakers[row["speaker_id"]].append(index)
    strata = collections.defaultdict(list)
    for speaker, indices in sorted(speakers.items()):
        labels = tuple(sorted({a[i]["label"] for i in indices}))
        strata[labels].append(speaker)
    rng = np.random.default_rng(seed)
    samples = {metric: [] for metric in common}
    for _ in range(resamples):
        ba, bb = [], []
        number = 0
        for candidates in strata.values():
            for speaker in rng.choice(candidates, len(candidates), replace=True):
                # Repeated speakers are distinct bootstrap cluster copies.
                for index in speakers[speaker]:
                    ba.append(dict(a[index], speaker_id=f"bootstrap-{number}"))
                    bb.append(dict(b[index], speaker_id=f"bootstrap-{number}"))
                number += 1
        ma, mb = values(ba), values(bb)
        for metric in common:
            samples[metric].append(ma[metric] - mb[metric])
    metrics = {}
    for metric in common:
        low, high = np.quantile(samples[metric], [.025, .975])
        metrics[metric] = {"a": va[metric], "b": vb[metric], "a_minus_b": va[metric] - vb[metric],
                           "low": float(low), "high": float(high),
                           "improvement_direction": "negative" if metric.endswith("wer") else "positive"}
    return {"created_at": utcnow(), "clips": len(a), "speakers": len(speakers),
            "paired_cohort_digest": digest([(r["id"], r["speaker_id"], r["label"],
                                             digest(r.get("reference_pt")), digest(r.get("reference_en"))) for r in a]),
            "resamples": resamples, "seed": seed, "unit": "speaker",
            "stratified_by_reference_label_set": True, "metrics": metrics,
            "interpretation": "Paired percentile intervals on this fixed cohort; not a guarantee of generalization or correction for adaptive recipe selection."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new paired-evidence output; old evidence is immutable")
    result = compare(read_jsonl(args.a), read_jsonl(args.b), resamples=args.resamples, seed=args.seed)
    result["private_prediction_digests"] = {"a": digest(read_jsonl(args.a)), "b": digest(read_jsonl(args.b))}
    write_json(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
