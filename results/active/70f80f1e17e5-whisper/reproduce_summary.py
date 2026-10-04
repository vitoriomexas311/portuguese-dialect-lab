"""Saved exploratory regional AL evidence only; never load models/audio/test."""
from pathlib import Path
import hashlib
import json
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
sources = sorted(root.glob("*-s*-*.json"))
rows = [(path, json.loads(path.read_text())) for path in sources]
assert len(rows) == 18 and all(r["status"] == "completed" and r["benchmark_track"] == "exploratory" for _, r in rows)
assert len({r["benchmark_identity"] for _, r in rows}) == 1
assert len({r["evaluation_digest"] for _, r in rows}) == 1
for seed in (17, 42, 73):
    assert len({r["initial_seed_digest"] for _, r in rows if r["seed"] == seed}) == 1
strategies = sorted({r["strategy"] for _, r in rows})
summary = {}
for strategy in strategies:
    rr = sorted([r for _, r in rows if r["strategy"] == strategy], key=lambda r: r["seed"])
    values = [r["area_under_learning_curve"] for r in rr]
    summary[strategy] = dict(mean=statistics.mean(values), minimum=min(values), maximum=max(values),
                             seed_values={str(r["seed"]): r["area_under_learning_curve"] for r in rr})
artifact = dict(benchmark_identity=rows[0][1]["benchmark_identity"], evaluation_digest=rows[0][1]["evaluation_digest"],
                feature="whisper", benchmark_track="exploratory", labels=rows[0][1]["labels"], seeds=[17, 42, 73],
                plot_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                source_files={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path, _ in rows},
                strategy_aulc=summary, pool_seconds=rows[0][1]["pool_seconds"],
                interpretation="Negative regional result: no tested selector beats random acquisition in mean AULC; three seeds, no significance claim.")
(root / "summary.json").write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
fig = plt.figure(figsize=(15, 9), layout="constrained")
grid = fig.add_gridspec(2, 3)
for column, seed in enumerate((17, 42, 73)):
    ax = fig.add_subplot(grid[0, column])
    for strategy in strategies:
        row = next(r for _, r in rows if r["seed"] == seed and r["strategy"] == strategy)
        ax.plot([p["labeled_seconds"] / 60 for p in row["rounds"]],
                [p["metrics"]["speaker_balanced_macro_f1"] for p in row["rounds"]], "o-", label=strategy, markersize=3)
    first = next(r for _, r in rows if r["seed"] == seed)
    start = first["rounds"][0]["labeled_seconds"] / first["pool_seconds"]
    ax.set(ylim=(0, 1), xlabel="Actually revealed read-audio minutes", ylabel="Development macro-F1",
           title=f"Seed {seed}: initial {start:.1%} of pool")
    if column == 2: ax.legend(fontsize=7)
ax = fig.add_subplot(grid[1, :])
for i, strategy in enumerate(strategies):
    row = summary[strategy]
    ax.plot([row["minimum"], row["maximum"]], [i, i], color=f"C{i}")
    ax.scatter(list(row["seed_values"].values()), [i] * 3, color=f"C{i}", alpha=.7)
    ax.scatter(row["mean"], i, color="black", marker="D", s=30)
ax.set(xlim=(0, 1), yticks=range(len(strategies)), yticklabels=strategies,
       xlabel="Normalized AULC over actual run budget interval", title="Three seed points and observed range; black diamond = mean (not a CI)")
fig.suptitle("Exploratory five-label regional self-report task: 13 development groups\nRetrospective whole-speaker label revelation; no mean AULC improvement over random acquisition", fontsize=12)
for extension in ("png", "svg"): fig.savefig(root / f"regional-active-learning.{extension}", dpi=160, bbox_inches="tight")
plt.close(fig)
print(json.dumps(summary, indent=2))
