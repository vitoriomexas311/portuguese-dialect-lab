"""Retrospective variable-budget read-utterance aggregation, validation only."""
from __future__ import annotations
import argparse
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from .benchmark import DataError
from .cohort_reporting import cohort_spec
from .io import digest, revision, utcnow, write_json
from .metrics import speaker_weights


def parse_predictions(run):
    if run.get("status") != "completed" or run.get("evaluation_split") != "dev":
        raise DataError("Only completed saved validation predictions may be analyzed")
    labels = run.get("labels", [])
    rows = run.get("predictions", [])
    if len(labels) < 2 or not rows:
        raise DataError("Missing supported label order or prediction rows")
    index = {label: i for i, label in enumerate(labels)}
    ids, speakers, y, probabilities = [], [], [], []
    for row in rows:
        if not row.get("id_hash") or not row.get("speaker_hash") or row.get("reference") not in index:
            raise DataError("Missing prediction identity or supported reference")
        ids.append(row["id_hash"]); speakers.append(row["speaker_hash"])
        y.append(index[row["reference"]]); probabilities.append(row["probabilities"])
    if len(ids) != len(set(ids)):
        raise DataError("Duplicate saved clip identities")
    y, p, speakers = np.asarray(y), np.asarray(probabilities, dtype=float), np.asarray(speakers)
    if set(y) != set(range(len(labels))):
        raise DataError("Every declared class needs a saved validation reference")
    if p.shape != (len(rows), len(labels)) or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1, atol=1e-5):
        raise DataError("Invalid saved probability matrix")
    for speaker in set(speakers):
        if len(set(y[speakers == speaker])) != 1:
            raise DataError("Aggregation requires a constant supplied reference label per speaker group")
    return ids, speakers, y, p


def aggregate_probabilities(y, p, speakers):
    unique = sorted(set(speakers))
    target, average, counts = [], [], []
    for speaker in unique:
        mask = speakers == speaker
        if len(set(y[mask])) != 1: raise DataError("Inconsistent speaker-group reference")
        target.append(int(y[mask][0])); average.append(p[mask].mean(0)); counts.append(int(mask.sum()))
    return unique, np.asarray(target), np.asarray(average), counts


def _f1(y, p, speakers, k):
    return float(f1_score(y, p.argmax(1), labels=list(range(k)), average="macro", sample_weight=speaker_weights(speakers), zero_division=0))


def paired_bootstrap(y, p, speakers, n=1000, seed=42):
    """Resample whole groups within reference class; preserve duplicate draws."""
    if n < 1: raise ValueError("At least one bootstrap replicate required")
    unique, group_y, group_p, _ = aggregate_probabilities(y, p, speakers)
    groups = {speaker: np.flatnonzero(speakers == speaker) for speaker in unique}
    strata = {label: np.flatnonzero(group_y == label) for label in sorted(set(group_y))}
    rng = np.random.default_rng(seed); differences = []
    for _ in range(n):
        selected = np.concatenate([rng.choice(indices, len(indices), replace=True) for indices in strata.values()])
        indices, new_speakers = [], []
        for draw, group_index in enumerate(selected):
            clips = groups[unique[int(group_index)]]
            indices.extend(clips); new_speakers.extend([f"draw-{draw}"] * len(clips))
        ix = np.asarray(indices, dtype=int)
        utterance = _f1(y[ix], p[ix], new_speakers, p.shape[1])
        aggregated = float(f1_score(group_y[selected], group_p[selected].argmax(1), labels=list(range(p.shape[1])), average="macro", zero_division=0))
        differences.append(aggregated - utterance)
    return {"difference_low": float(np.quantile(differences, .025)), "difference_high": float(np.quantile(differences, .975)),
            "replicates": n, "seed": seed, "confidence_level": .95, "unit": "speaker group", "stratified_by_reference_class": True,
            "paired_outcomes": True, "repeated_group_copies_have_distinct_bootstrap_IDs": True,
            "interpretation": "percentile uncertainty under this small fixed read-speech cohort; no formal superiority claim"}


def analyze_run(run, n=1000, seed=42):
    ids, speakers, y, p = parse_predictions(run)
    unique, group_y, grouped, counts = aggregate_probabilities(y, p, speakers)
    utterance, aggregated = _f1(y, p, speakers, len(run["labels"])), _f1(group_y, grouped, unique, len(run["labels"]))
    recorded = run.get("metrics", {}).get("speaker_balanced_macro_f1")
    if recorded is not None and not np.isclose(utterance, recorded, atol=1e-9):
        raise DataError("Recomputed utterance score disagrees with saved evidence")
    return {"run_id": run["run_id"], "method_id": run["method_id"], "labels": run["labels"],
            "utterance_speaker_weighted_macro_f1": utterance, "all_read_clips_mean_probability_macro_f1": aggregated,
            "difference": aggregated - utterance, "bootstrap_difference_interval": paired_bootstrap(y, p, speakers, n, seed),
            "speaker_groups": len(unique), "clips": len(ids), "clips_per_group_min": min(counts), "clips_per_group_max": max(counts),
            "clips_per_group_counts": dict(sorted(Counter(counts).items())),
            "groups_per_class": {label: int(sum(group_y == i)) for i, label in enumerate(run["labels"])},
            "per_clip_duration_cap_seconds": run.get("condition_seconds"),
            "actual_per_group_audio_duration": "not recorded in prediction JSON; cannot infer continuous-speech duration",
            "new_method_count": 0}


def analyze_runs(paths, output="results/aggregation", n=1000, seed=42):
    rows = []
    for path in paths:
        if "-test-" in Path(path).name:
            raise DataError("Sealed-test evidence paths are outside this validation diagnostic")
        run = json.loads(Path(path).read_text())
        parse_predictions(run)
        rows.append((Path(path), run))
    if not rows: raise DataError("Provide at least one explicit validation evidence path")
    if len({run["method_id"] for _, run in rows}) != len(rows):
        raise DataError("Provide one explicit configuration per method, not duplicate method variants")
    specs = [cohort_spec(run) for _, run in rows]
    if any(spec is None for spec in specs) or len({digest(spec) for spec in specs}) != 1:
        raise DataError("Do not combine different saved validation cohorts")
    # Pairing checks use saved identities/annotations only, never audio/manifests.
    pairing = [{p["id_hash"]: (p["speaker_hash"], p["reference"]) for p in run["predictions"]} for _, run in rows]
    if any(item != pairing[0] for item in pairing):
        raise DataError("Saved clip/group/reference pairing differs across runs")
    directory = Path(output) / (digest(specs[0])[:16] + "-variable-read-clips")
    directory.mkdir(parents=True, exist_ok=True)
    results = []
    for path, run in rows:
        result = analyze_run(run, n, seed)
        result.update(evidence_path=str(path), evidence_digest=digest(run), source_code_commit=run.get("code_commit"))
        results.append(result)
    artifact = {"generated_at": utcnow(), "analysis_code_commit": revision(), "cohort": specs[0], "results": results,
                "scope": "completed validation JSON only; variable evidence budget and output unit differ",
                "limitations": ["All available retained read clips are averaged per supplied speaker group.",
                                "Not continuous 30-second speech, and not the original fixed-per-clip ten-second accuracy.",
                                "Contributor hashes are supplied groups, not independently verified people.",
                                "No new model, method ID, training, prospective annotation or test result is produced."]}
    write_json(directory / "analysis.json", artifact)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    sample = results[0]
    fig.suptitle(f"Validation diagnostic: {sample['speaker_groups']} supplied groups, {len(sample['labels'])} labels; {sample['clips_per_group_min']}–{sample['clips_per_group_max']} read clips/group", fontsize=11)
    for i, result in enumerate(results):
        axes[0].plot([0, 1], [result["utterance_speaker_weighted_macro_f1"], result["all_read_clips_mean_probability_macro_f1"]], "o-", label=result["method_id"])
        low, high = result["bootstrap_difference_interval"]["difference_low"], result["bootstrap_difference_interval"]["difference_high"]
        axes[1].plot([low, high], [i, i], color=f"C{i % 10}", lw=2)
        axes[1].scatter(result["difference"], i, color=f"C{i % 10}")
    axes[0].set(xticks=[0, 1], xticklabels=["Per-read-clip predictions\n(speaker weighted)", "All retained read clips/group\n(mean probability)"], ylim=(0, 1), ylabel="Macro-F1", title="Different evidence budget and prediction unit")
    axes[0].legend()
    axes[1].axvline(0, color="gray", lw=1)
    axes[1].set(yticks=range(len(results)), yticklabels=[r["method_id"] for r in results], xlabel="Aggregated minus per-clip macro-F1", title=f"Paired class-stratified group bootstrap ({n})")
    for extension in ("png", "svg"): fig.savefig(directory / f"paired-comparison.{extension}", dpi=160, bbox_inches="tight")
    plt.close(fig)
    lines = ["# Variable-budget read-utterance aggregation: validation diagnostic", "",
             f"{sample['clips']} saved clips, {sample['speaker_groups']} supplied contributor groups, {len(sample['labels'])} self-reported labels. Each group supplies {sample['clips_per_group_min']}–{sample['clips_per_group_max']} retained read clips.", "",
             "This changes audio evidence per output and the prediction unit. It is **not continuous thirty-second speech and not the original ten-second-per-clip model accuracy**. Actual cumulative per-group audio durations are unavailable in saved prediction JSON.", "",
             "![Variable-budget paired diagnostic](paired-comparison.png)", "", "[Vector figure](paired-comparison.svg) · [Complete source/interval evidence](analysis.json)", "",
             "| Method | Speaker-weighted per-clip F1 | All read clips/group F1 | Difference | Paired percentile interval |", "|---|---:|---:|---:|---|"]
    for r in results:
        interval = r["bootstrap_difference_interval"]
        lines.append(f"| {r['method_id']} | {r['utterance_speaker_weighted_macro_f1']:.6f} | {r['all_read_clips_mean_probability_macro_f1']:.6f} | {r['difference']:+.6f} | [{interval['difference_low']:+.6f}, {interval['difference_high']:+.6f}] |")
    lines += ["", "The same speaker groups and outcomes are resampled together within reference class. Repeated group draws get distinct bootstrap identities so their multiplicity is preserved. With few groups per class, intervals are discrete and do not justify a formal state-of-the-art or superiority claim.", "",
              "Some models may benefit while another worsens. These results motivate testing whether requesting more independent speech helps an ambiguous dialect decision; they do not establish a continuous-audio policy. A future study needs fixed duration conditions, independent continuous recordings and held-out speakers/sources. No new method ID or additional completed detector is counted."]
    lines += ["", "Source validation evidence:", *[f"- [{run['run_id']}]({os.path.relpath(path.resolve(), directory.resolve())})" for path, run in rows]]
    (directory / "REPORT.md").write_text("\n".join(lines) + "\n")
    return artifact, directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output", default="results/aggregation")
    parser.add_argument("--bootstrap", type=int, default=1000); parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    _, directory = analyze_runs(args.runs, args.output, args.bootstrap, args.seed)
    print(directory)


if __name__ == "__main__": main()
