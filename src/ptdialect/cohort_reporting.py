"""Keep saved validation tasks separate while producing traceable comparisons."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np

from .costs import feature_cost
from .io import digest, revision, utcnow, write_json

KEY_FIELDS = ("labels", "evaluation_digest", "training_digest", "condition_seconds", "labeled_fraction", "seed", "benchmark_track")


def cohort_spec(run):
    if run.get("evaluation_split") != "dev" or any(run.get(k) is None for k in KEY_FIELDS):
        return None
    if not isinstance(run.get("method_id"), str) or not isinstance(run.get("run_id"), str):
        return None
    if not isinstance(run["labels"], list) or not run["labels"]:
        return None
    return {k: run[k] for k in KEY_FIELDS}


def group_validation(runs):
    """Group exact cohorts; optional conflicting dataset identities split further."""
    groups, unassigned = defaultdict(list), []
    for run in runs:
        spec = cohort_spec(run)
        if spec is None:
            if run.get("evaluation_split") == "dev":
                unassigned.append(run)
            continue
        groups[digest(spec)].append(run)
    final = {}
    for grouped in groups.values():
        known = {r["benchmark_identity"] for r in grouped if r.get("benchmark_identity")}
        if len(known) <= 1:
            final[digest(cohort_spec(grouped[0]))[:16]] = grouped
        else:
            # Same IDs with conflicting portable dataset identities must never
            # quietly combine; unknown identities stay in a separate group.
            for identity in sorted(known | ({"unknown"} if any(not r.get("benchmark_identity") for r in grouped) else set())):
                rr = [r for r in grouped if (r.get("benchmark_identity") or "unknown") == identity]
                spec = {**cohort_spec(rr[0]), "data_identity_partition": identity}
                final[digest(spec)[:16]] = rr
    return final, unassigned


def score(run):
    if run.get("status") != "completed":
        return None
    value = (run.get("metrics") or {}).get("speaker_balanced_macro_f1")
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1:
        return None
    return float(value)


def best_per_method(runs):
    best = {}
    for run in sorted(runs, key=lambda r: (r.get("started_at", ""), r.get("run_id", ""))):
        value = score(run)
        if value is not None and (run["method_id"] not in best or value > score(best[run["method_id"]])):
            best[run["method_id"]] = run
    return sorted(best.values(), key=lambda r: (-score(r), r["method_id"]))


def parameters(run):
    return run.get("estimator_parameters") or run.get("parameter_overrides") or {}


def confidence_status(run):
    status = run.get("confidence_status")
    return status if status in {"development-temperature-scaled", "calibrated", "temperature-scaled"} else "uncalibrated"


def cost_for_run(run, table):
    front = feature_cost(run.get("feature", "unknown"), table, identities=run.get("feature_identities", []))
    if not front["known"]:
        return {**front, "estimated_compute_rtf": None}
    if run.get("condition_seconds") != table.get("maximum_audio_seconds_condition", 10):
        return {"known": False, "estimated_compute_rtf": None, "reason": "duration differs from frontend timing condition"}
    identities = run.get("feature_identities", [])
    by_name = {identity.get("feature"): identity for identity in identities}
    for source in front["provenance"]:
        identity = source["identity"]
        candidate = by_name.get(identity["feature"])
        if candidate is None or any(candidate.get(k) != identity.get(k) for k in
                                    ("device", "max_seconds", "model_id", "revision", "implementation_sha256", "versions")):
            return {"known": False, "estimated_compute_rtf": None, "reason": "run frontend identity missing or incompatible with timing provenance"}
    audio, prediction = run.get("evaluation_audio_seconds"), run.get("predict_seconds")
    if not isinstance(audio, (int, float)) or not math.isfinite(audio) or audio <= 0 or not isinstance(prediction, (int, float)) or not math.isfinite(prediction) or prediction < 0:
        return {"known": False, "estimated_compute_rtf": None, "reason": "evaluation audio/prediction timing unavailable"}
    return {**front, "estimated_compute_rtf": front["estimated_rtf"] + prediction / audio,
            "classifier_rtf": prediction / audio}


def _adaptation(run):
    notes = []
    if run.get("method_id") in {"D32", "D33", "D34", "D35", "D36", "D37", "D38"}:
        notes.append("adaptive follow-up")
    if parameters(run):
        notes.append("parameter override " + json.dumps(parameters(run), sort_keys=True))
    if run.get("feature_model_overrides"):
        notes.append("checkpoint variant " + json.dumps(run["feature_model_overrides"], sort_keys=True))
    return "; ".join(notes) or "registered/default recipe"


def _escape(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def _link(run, prefix="../../"):
    return f"[{_escape(run.get('run_id', 'unknown'))}]({prefix}{run['_evidence_path']})"


def _coverage(runs):
    complete = [r for r in runs if score(r) is not None]
    output = {"evaluation_speakers": sorted({r["metrics"]["speakers"] for r in complete if r.get("metrics", {}).get("speakers") is not None}),
              "evaluation_clips": sorted({r["metrics"]["clips"] for r in complete if r.get("metrics", {}).get("clips") is not None}),
              "training_speakers": sorted({r["training_speakers"] for r in runs if r.get("training_speakers") is not None}),
              "label_levels": sorted({level for r in runs for level in r.get("label_levels", [])})}
    # Counts are derived only from saved anonymous prediction metadata, never
    # from reading manifests or model/audio artifacts during reporting.
    grouped = defaultdict(set)
    for run in complete:
        if run.get("predictions"):
            for prediction in run["predictions"]:
                if prediction.get("reference") and prediction.get("speaker_hash"):
                    grouped[prediction["reference"]].add(prediction["speaker_hash"])
            if grouped:
                break
    output["evaluation_speakers_by_label"] = {label: len(speakers) for label, speakers in grouped.items()}
    return output


def _task_description(spec, coverage):
    if set(spec["labels"]) == {"pt-BR", "pt-PT"}:
        return "Coarse national-variety classification; this does not validate fine Portuguese dialect coverage."
    if any("regional" in level for level in coverage["label_levels"]):
        return "Regional self-report classification; label overlap and small contributor groups limit geographic interpretation."
    return "Classification of the exact saved label set; domain/hierarchy claims require the corresponding recorded labels and provenance."


def _source_row(run, selected_ids, table):
    return {"run_id": run.get("run_id"), "method_id": run.get("method_id"), "method_name": run.get("method_name"),
            "status": run.get("status"), "macro_f1": score(run), "selected_method_point": run.get("run_id") in selected_ids,
            "parameters": parameters(run), "feature_model_overrides": run.get("feature_model_overrides", {}),
            "adaptation": _adaptation(run), "confidence_status": confidence_status(run),
            "feature": run.get("feature"), "cost": cost_for_run(run, table) if score(run) is not None else None,
            "metrics": run.get("metrics") if score(run) is not None else None,
            "code_commit": run.get("code_commit"), "evidence_path": run["_evidence_path"],
            "evidence_digest": run["_evidence_digest"], "error": run.get("error")}


def _plot(directory, spec, selected, sources):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(selected)
    fig, axes = plt.subplots(2, 2, figsize=(16, max(9, min(18, 5 + .25 * n))), layout="constrained")
    label_title = ", ".join(spec["labels"])
    fig.suptitle(f"Saved validation cohort: {spec['benchmark_track']}; {len(spec['labels'])} labels\n{label_title}", fontsize=11)
    if not selected:
        for ax in axes.flat:
            ax.text(.5, .5, "No completed measured validation result", ha="center", va="center", transform=ax.transAxes)
            ax.axis("off")
    else:
        ids = [r["method_id"] + (" *" if parameters(r) or r.get("feature_model_overrides") else "") for r in selected]
        axes[0, 0].barh(ids[::-1], [score(r) for r in selected][::-1], color="#28628d")
        axes[0, 0].set(xlim=(0, 1), xlabel="Speaker-balanced macro-F1", title="One best validation configuration per method (* override)")
        recall = np.array([[r.get("metrics", {}).get("per_class_recall", {}).get(label, np.nan) for label in spec["labels"]] for r in selected])
        masked = np.ma.masked_invalid(recall)
        image = axes[0, 1].imshow(masked, aspect="auto", vmin=0, vmax=1, cmap="Blues")
        axes[0, 1].set(xticks=range(len(spec["labels"])), xticklabels=spec["labels"], yticks=range(n), yticklabels=ids, title="Per-class recall; blank means unavailable")
        axes[0, 1].tick_params(axis="x", labelrotation=35)
        if recall.size <= 180:
            for (i, j), value in np.ndenumerate(recall):
                if np.isfinite(value):
                    axes[0, 1].text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7, color="white" if value > .6 else "black")
        fig.colorbar(image, ax=axes[0, 1], label="Speaker-weighted recall")
        drawn = 0
        for run in selected[:3]:
            curve = [p for p in run.get("metrics", {}).get("accuracy_coverage", []) if p.get("accuracy") is not None]
            if curve:
                curve = sorted(curve, key=lambda p: p["coverage"])
                axes[1, 0].plot([p["coverage"] for p in curve], [p["accuracy"] for p in curve], "o-", label=f"{run['method_id']} ({confidence_status(run)})")
                drawn += 1
        axes[1, 0].set(xlim=(0, 1.02), ylim=(0, 1.03), xlabel="Accepted speaker-weighted coverage", ylabel="Accuracy among accepted clips", title="Saved confidence curves; scaling is not a guarantee")
        if drawn:
            axes[1, 0].legend(fontsize=7)
        else:
            axes[1, 0].text(.5, .5, "Coverage curves unavailable", ha="center", transform=axes[1, 0].transAxes)
        source_by_id = {r["run_id"]: r for r in sources}
        known = []
        for run in selected:
            cost = source_by_id[run["run_id"]]["cost"]
            if cost["known"] and cost["estimated_compute_rtf"] is not None:
                known.append((run, cost["estimated_compute_rtf"]))
        for run, value in known:
            axes[1, 1].scatter(value, score(run), s=25)
            axes[1, 1].annotate(run["method_id"], (value, score(run)), fontsize=7, xytext=(3, 2), textcoords="offset points")
        axes[1, 1].set(ylim=(0, 1.03), xlabel="Estimated frontend + observed head seconds/audio second", ylabel="Validation macro-F1", title=f"Known compatible compute estimates only ({len(known)}/{n})")
        if known and all(value > 0 for _, value in known):
            axes[1, 1].set_xscale("log")
        if not known:
            axes[1, 1].text(.5, .5, "No compatible frontend cost evidence", ha="center", transform=axes[1, 1].transAxes)
    for extension in ("svg", "png"):
        fig.savefig(directory / f"comparison.{extension}", dpi=160, bbox_inches="tight")
    plt.close(fig)


def report_all(results_root="results", make_figures=True):
    """Generate comparison artifacts using saved JSON only; never access audio."""
    root = Path(results_root)
    root.mkdir(parents=True, exist_ok=True)
    runs, read_errors = [], []
    for path in sorted((root / "experiments").glob("D*/*.json")):
        try:
            run = json.loads(path.read_text())
            run.update(_evidence_path=str(path.relative_to(root)), _evidence_digest=digest(run))
            runs.append(run)
        except (OSError, ValueError) as exc:
            read_errors.append({"path": str(path.relative_to(root)), "error": str(exc)})
    cost_path = root / "infrastructure/feature-costs.json"
    cost_table = json.loads(cost_path.read_text()) if cost_path.exists() else {"features": {}}
    grouped, unassigned = group_validation(runs)
    index = ["# Validation cohorts: separate tasks and fixed comparisons", "", f"Generated {utcnow()} from saved JSON only.", "",
             "Each row is a separate task/data/sampling condition. There is no overall winner across national varieties, regional labels, source/domain challenges or hierarchical tasks. Missing/failed scores are unmeasured, never zero.", "",
             "| Cohort | Track | Labels | Duration / seed | Measured methods | Saved runs |", "|---|---|---|---|---:|---:|"]
    generated = []
    for key, cohort in sorted(grouped.items()):
        spec = cohort_spec(cohort[0]); coverage = _coverage(cohort); selected = best_per_method(cohort)
        directory = root / "cohorts" / key; directory.mkdir(parents=True, exist_ok=True)
        chosen_ids = {r["run_id"] for r in selected}
        sources = [_source_row(r, chosen_ids, cost_table) for r in cohort]
        artifact = {"generated_at": utcnow(), "code_commit": revision(), "cohort_key": key, "cohort": spec,
                    "coverage": coverage, "benchmark_identities": sorted({r["benchmark_identity"] for r in cohort if r.get("benchmark_identity")}),
                    "source_cost_table_digest": digest(cost_table), "selection_policy": "highest saved validation score within each method; adaptive maxima, not independent assessment",
                    "selected_run_ids": sorted(chosen_ids), "all_runs": sources}
        write_json(directory / "source-table.json", artifact)
        with (directory / "source-table.csv").open("w", newline="") as stream:
            fields = ("run_id", "method_id", "status", "macro_f1", "selected_method_point", "parameters", "feature_model_overrides", "adaptation", "confidence_status", "feature", "estimated_compute_rtf", "evidence_path", "evidence_digest", "code_commit")
            writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
            for row in sources:
                output = {k: row.get(k) for k in fields}
                output["parameters"] = json.dumps(row["parameters"], sort_keys=True)
                output["feature_model_overrides"] = json.dumps(row["feature_model_overrides"], sort_keys=True)
                output["estimated_compute_rtf"] = row["cost"].get("estimated_compute_rtf") if row["cost"] else None
                writer.writerow(output)
        if make_figures:
            _plot(directory, spec, selected, sources)
        lines = [f"# Validation cohort {key}", "", _task_description(spec, coverage), "",
                 f"Labels: {', '.join('`'+x+'`' for x in spec['labels'])}.", "",
                 f"Track `{spec['benchmark_track']}`; duration cap {spec['condition_seconds']} s; seed {spec['seed']}; labeled fraction {spec['labeled_fraction']}.", "",
                 f"Saved evaluation accounts: {coverage['evaluation_speakers'] or 'unrecorded'}; clips: {coverage['evaluation_clips'] or 'unrecorded'}; training accounts: {coverage['training_speakers'] or 'unrecorded'}.", "",
                 f"Per-label evaluation accounts from saved prediction metadata: `{json.dumps(coverage['evaluation_speakers_by_label'], sort_keys=True)}`. Empty means unrecorded. Accounts are supplied contributor groups, not independently verified real-person identities.", "",
                 f"Evaluation digest `{spec['evaluation_digest']}`; training digest `{spec['training_digest']}`.", "",
                 "Only exact labels, evaluation/training IDs, duration, fraction, seed and track are compared. Conflicting recorded portable dataset identities are additionally separated. These results cannot be generalized to unrepresented Portuguese varieties or a different source collection.", "",
                 "[JSON source table](source-table.json) · [CSV source table](source-table.csv)", ""]
        if make_figures:
            lines += ["![Matched validation comparison](comparison.png)", "", "[Vector figure](comparison.svg)", ""]
        lines += ["## One validation configuration per method", "",
                  "The highest observed validation configuration within each method supplies its point. Parameter variants and adaptive follow-ups are marked; they do not increase independent method counts. This presentation does not replace the campaign's frozen accuracy/speed tie policy.", "",
                  "| Method | Macro-F1 | Configuration | Estimated compute RTF | Selected evidence |", "|---|---:|---|---:|---|"]
        source_by_id = {r["run_id"]: r for r in sources}
        for run in selected:
            cost = source_by_id[run["run_id"]]["cost"]
            display_cost = f"{cost['estimated_compute_rtf']:.6f}" if cost["known"] else "unknown"
            lines.append(f"| {run['method_id']} {_escape(run.get('method_name', ''))} | {score(run):.6f} | {_escape(_adaptation(run))} | {display_cost} | {_link(run)} |")
        if not selected:
            lines += ["", "No completed, valid score exists in this cohort."]
        lines += ["", "Confidence curves default to uncalibrated unless an explicit saved status identifies scaling. Temperature scaling is not an out-of-distribution guarantee. Cost estimates exclude decoding/loading and remain unknown when timing provenance is missing or incompatible; cached feature wall time is never deployment latency.", "",
                  "## All saved validation attempts", "", "| Method | Status | Macro-F1 | Configuration | Evidence |", "|---|---|---:|---|---|"]
        for run in cohort:
            value = score(run); text = f"{value:.6f}" if value is not None else "unmeasured"
            lines.append(f"| {_escape(run.get('method_id'))} | {_escape(run.get('status'))} | {text} | {_escape(_adaptation(run))} | {_link(run)} |")
        (directory / "REPORT.md").write_text("\n".join(lines) + "\n")
        index.append(f"| [{key}](cohorts/{key}/REPORT.md) | {_escape(spec['benchmark_track'])} | {_escape(', '.join(spec['labels']))} | {spec['condition_seconds']} s / {spec['seed']} | {len(selected)} | {len(cohort)} |")
        generated.append({"key": key, "measured_methods": len(selected), "saved_runs": len(cohort)})
    index += ["", "## Incomplete or unassigned validation records", "", "Records missing exact cohort identity cannot contribute a plotted score or comparison.", ""]
    for run in unassigned:
        index.append(f"- {_link(run, '')}: {_escape(run.get('status'))}; {_escape(run.get('error', 'missing cohort metadata'))}")
    if not unassigned:
        index.append("None.")
    tests = [r for r in runs if r.get("evaluation_split") == "test"]
    index += ["", "## Frozen-test evidence kept separate", "", "These records never choose the validation best configuration and do not enter validation figures or source tables. No cross-task or multi-seed test aggregation is performed here.", "",
              "| Method | Labels | Status | Test macro-F1 | Freeze metadata | Evidence |", "|---|---|---|---:|---|---|"]
    for run in tests:
        value = score(run); text = f"{value:.6f}" if value is not None else "unmeasured"
        index.append(f"| {_escape(run.get('method_id'))} | {_escape(', '.join(run.get('labels', [])))} | {_escape(run.get('status'))} | {text} | {'recorded' if run.get('selection_freeze') else 'not recorded'} | {_link(run, '')} |")
    if not tests:
        index += ["", "No saved frozen-test record yet."]
    if read_errors:
        index += ["", "Unreadable JSON records were excluded:", *[f"- `{r['path']}`: {_escape(r['error'])}" for r in read_errors]]
    (root / "COHORTS.md").write_text("\n".join(index) + "\n")
    return {"cohorts": generated, "unassigned_validation_records": len(unassigned), "test_records_separate": len(tests), "read_errors": read_errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    print(json.dumps(report_all(args.results), indent=2))


if __name__ == "__main__":
    main()
