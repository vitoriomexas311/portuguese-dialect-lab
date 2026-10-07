"""Generate figures and Markdown only from saved experiment evidence."""
from __future__ import annotations

import collections
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .io import digest,utcnow, write_json


def _load(pattern):
    return [json.loads(p.read_text()) for p in sorted(Path(".").glob(pattern))]


def _save(fig, name):
    root = Path("results/figures")
    root.mkdir(parents=True, exist_ok=True)
    fig.savefig(root / f"{name}.svg", bbox_inches="tight")
    fig.savefig(root / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def active_plot_cohort(records, reference=None):
    """One detector, representation and population per acquisition comparison."""
    cohorts=collections.defaultdict(list)
    for row in records:
        if row.get('status')!='completed' or not row.get('rounds'):continue
        if reference and (row.get('labels')!=reference['labels'] or
                          row.get('benchmark_identity')!=reference.get('benchmark_identity')):continue
        key=(row.get('benchmark_identity'),row.get('evaluation_digest'),tuple(row.get('labels',[])),
             row.get('feature'),row.get('detector_method'),row.get('pool_seconds'),
             row.get('training_candidate_digest'),len(row['rounds']),
             digest(row.get('feature_audit',{}).get('feature_identities',[])))
        cohorts[key].append(row)
    if not cohorts:return []
    preferred=[rows for rows in cohorts.values() if reference and reference.get('method_id')=='D27'
               and rows[0].get('detector_method')=='D27']
    chosen=max(preferred or list(cohorts.values()),key=lambda rows:len({(r['strategy'],r['seed']) for r in rows}))
    # Repeated executions do not create independent training seeds.
    unique={}
    for row in sorted(chosen,key=lambda r:r.get('created_at','')):unique[(row['strategy'],row['seed'])]=row
    return list(unique.values())


def report():
    from .methods import METHODS, PRIMARY_METHOD_IDS
    runs = _load("results/experiments/D*/*.json")
    active = _load("results/active/**/*.json")
    complete = [r for r in runs if r.get("status") == "completed"]
    # A screening cohort must have identical evaluation IDs, labels, task, duration,
    # labeled fraction and training seed design. Do not mix scores across benchmarks.
    cohorts = collections.defaultdict(list)
    for r in complete:
        key = (r["evaluation_split"], tuple(r["labels"]), r["evaluation_digest"],
               r["condition_seconds"], r["training_digest"], r["labeled_fraction"], r["seed"])
        cohorts[key].append(r)
    primary = max((v for k, v in cohorts.items() if k[0] == "dev"), key=lambda v: len({r["method_id"] for r in v}), default=[])
    latest = {}
    for r in sorted(primary, key=lambda r: r["started_at"]):
        mid = r["method_id"]
        if mid not in latest or r["metrics"]["speaker_balanced_macro_f1"] > latest[mid]["metrics"]["speaker_balanced_macro_f1"]:
            latest[mid] = r
    ordered = sorted(latest.values(), key=lambda r: r["metrics"]["speaker_balanced_macro_f1"], reverse=True)
    table = []
    for mid, spec in METHODS.items():
        rr = [r for r in runs if r["method_id"] == mid]
        done = [r for r in rr if r["status"] == "completed"]
        chosen = latest.get(mid)
        table.append({"method_id": mid, "name": spec["name"], "family": spec["family"],
                      "status": "completed" if done else rr[-1]["status"] if rr else "not_run",
                      "completed_runs": len(done), "attempted_runs": len(rr),
                      "comparable_dev_macro_f1": chosen["metrics"]["speaker_balanced_macro_f1"] if chosen else None})
        doc = Path("results/methods") / f"{mid}.md"
        doc.parent.mkdir(parents=True, exist_ok=True)
        lines = [f"# {mid}: {spec['name']}", "", spec["description"], "",
                 f"Family: `{spec['family']}`. Feature: `{spec['feature']}`.", "",
                 "All experiment configurations below are distinct from synthetic interface checks.", "",
                 "| Run | Split | Status | Macro-F1 | Evidence |", "|---|---|---|---:|---|"]
        for r in rr:
            score = r.get("metrics", {}).get("speaker_balanced_macro_f1")
            score_str = f"{score:.4f}" if score is not None else "unmeasured"
            lines.append(f"| {r['run_id']} | {r['evaluation_split']} | {r['status']} | {score_str} | [JSON](../experiments/{mid}/{r['run_id']}.json) |")
        if not rr:
            lines += ["", "Not run. No dialect-accuracy result exists."]
        else:
            for r in rr:
                if r.get("error"):
                    lines += ["", f"- `{r['run_id']}`: {r['error']}"]
        lines += ["", "See the [method specification](../../docs/methods/README.md) for implementation and license limitations."]
        doc.write_text("\n".join(lines) + "\n")
    counts = collections.Counter(row["status"] for row in table)
    write_json("results/leaderboard.json", {"generated_at": utcnow(), "methods": table,
               "status_counts": dict(counts), "comparable_cohort_run_ids": [r["run_id"] for r in ordered],
               "note": "Scores are validation selection evidence, not final test accuracy. Empty results are not zero accuracy."})
    if ordered:
        fig, ax = plt.subplots(figsize=(9, max(4, len(ordered) * .28)))
        names = [r["method_id"] + " " + r["method_name"] for r in ordered]
        scores = [r["metrics"]["speaker_balanced_macro_f1"] for r in ordered]
        ax.barh(names[::-1], scores[::-1], color="#245d88")
        ax.set(xlim=(0, 1), xlabel="Speaker-balanced macro-F1 (validation)",
               title=f"Matched {ordered[0].get('benchmark_track','unspecified')} development; {len(ordered[0]['labels'])} supplied labels")
        _save(fig, "detector-screening")
        best = ordered[0]
        matrix = np.asarray(best["metrics"]["confusion_matrix"])
        matrix /= np.maximum(matrix.sum(axis=1, keepdims=True), 1e-9)
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
        ax.set(xticks=range(len(best["labels"])), yticks=range(len(best["labels"])),
               xticklabels=best["labels"], yticklabels=best["labels"], xlabel="Predicted", ylabel="Reference",
               title=f"{best['method_id']}: validation confusion")
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
        fig.colorbar(im, ax=ax)
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color="white" if value > .6 else "black")
        _save(fig, "validation-confusion")
        fig, ax = plt.subplots(figsize=(6, 4))
        for r in ordered[:3]:
            curve = [x for x in r["metrics"]["accuracy_coverage"] if x["accuracy"] is not None]
            ax.plot([x["coverage"] for x in curve], [x["accuracy"] for x in curve], "o-", label=r["method_id"])
        ax.set(xlabel="Accepted coverage (speaker weighted)", ylabel="Accuracy among accepted examples", ylim=(0, 1.03), title="Confidence threshold trade-off (uncalibrated)")
        ax.legend(); _save(fig, "accuracy-coverage")
        fig, ax = plt.subplots(figsize=(6, 4))
        for r in ordered:
            ax.scatter(r["fit_seconds"], r["metrics"]["speaker_balanced_macro_f1"])
            ax.annotate(r["method_id"], (r["fit_seconds"], r["metrics"]["speaker_balanced_macro_f1"]), fontsize=7)
        ax.set(xlabel="Classifier fit seconds (feature extraction excluded)", ylabel="Validation macro-F1", title="Classifier training cost and quality")
        _save(fig, "classifier-cost-quality")
    benchmark_path = Path("results/data/benchmark.json")
    if benchmark_path.exists():
        benchmark = json.loads(benchmark_path.read_text())
        ll = benchmark.get("labels", {})
        if ll:
            fig, axes = plt.subplots(1, 2, figsize=(9, 4))
            labels = list(ll)
            axes[0].bar(labels, [ll[x]["speakers"] for x in labels]); axes[0].set(title="Available grouped speakers", ylabel="Speakers")
            axes[1].bar(labels, [ll[x]["minutes_10s_condition"] for x in labels]); axes[1].set(title="Usable capped audio", ylabel="Minutes (first 10 seconds per clip)")
            _save(fig, "benchmark-coverage")
    aa = active_plot_cohort(active,ordered[0] if ordered else None)
    if aa:
        fig, ax = plt.subplots(figsize=(8, 5))
        for strategy in sorted({r["strategy"] for r in aa}):
            rr = [r for r in aa if r["strategy"] == strategy]
            ys = np.asarray([[x["metrics"]["speaker_balanced_macro_f1"] for x in r["rounds"]] for r in rr])
            xs = np.asarray([[x["labeled_seconds"] / 60 for x in r["rounds"]] for r in rr])
            ax.plot(xs.mean(axis=0), ys.mean(axis=0), "o-", label=strategy)
            ax.fill_between(xs.mean(axis=0), ys.min(axis=0), ys.max(axis=0), alpha=.1)
        description=aa[0].get('detector_method') or f"linear {aa[0]['feature']}"
        ax.set(xlabel="Revealed labeled audio minutes", ylabel="Validation macro-F1",
               title=f"Simulated active learning ({description}); bands are seed ranges")
        ax.legend(); _save(fig, "active-learning")
    lines = ["# Campaign 001: current evidence", "", f"Generated {utcnow()}.", "",
             "Dialect detection is primary; transcription and English translation are subsequent tasks.", "",
             f"Completed primary configurations: **{sum(r['status'] == 'completed' for r in table if r['method_id'] in PRIMARY_METHOD_IDS)} / {len(PRIMARY_METHOD_IDS)}**. "
             f"Completed supplemental configurations: **{sum(r['status'] == 'completed' for r in table if r['method_id'] not in PRIMARY_METHOD_IDS)} / {len(METHODS)-len(PRIMARY_METHOD_IDS)}**. Attempted runs: {len(runs)}.", "",
             "Completion counts span separate task-specific cohorts: source-adaptation and hierarchy methods require their own audited data. They are not thirty measurements on one common task.", "",
             "The score column below uses one exact matched development cohort. Consult [all matched cohort reports](COHORTS.md) for the national, regional, broad-region, hierarchy and domain comparisons.", "",
             f"Displayed labels: `{', '.join(ordered[0]['labels']) if ordered else 'none'}`. No final-test score enters this table.", "",
             "| ID | Method | Status across tasks | Comparable validation macro-F1 |", "|---|---|---|---:|"]
    for row in table:
        score = row["comparable_dev_macro_f1"]
        display = f"{score:.4f}" if score is not None else "unmeasured"
        lines.append(f"| [{row['method_id']}](methods/{row['method_id']}.md) | {row['name']} | {row['status']} | {display} |")
    lines += ["", "## Interpretation limits", "",
              "The table does not demonstrate coverage of every Portuguese dialect. A broad pt-BR/pt-PT variety task is not a fine-grained regional dialect task. Source, speaker, demographic, topic and read-speech confounds must be considered.", "",
              "Validation scores select candidates. Final-test results and group intervals must be reported separately. Uncertainty thresholds shown without a calibration record are uncalibrated. Cached extraction wall times are not end-to-end deployment latency.", "",
              "Synthetic interface tests are not dialect-quality evidence. Missing or failed measurements remain explicitly unmeasured."]
    Path("results/REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(dict(counts), indent=2))
