"""Plot completed LoRA training evidence without rerunning models or touching test."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
FOLDER = ROOT / "results/experiments/D35"


def main():
    adaptations = [json.loads(p.read_text()) for p in FOLDER.glob("*.json")]
    trained = [r for r in adaptations if r.get("mode") == "train" and r.get("status") == "completed"]
    if len(trained) != 1:
        raise ValueError("This summary is specific to the first single completed adaptation study")
    run = trained[0]
    matched = {}
    for method in ("D11", "D27"):
        for path in sorted((ROOT / "results/experiments" / method).glob("*.json")):
            row = json.loads(path.read_text())
            fields = ("benchmark_identity", "training_digest", "evaluation_digest", "seed", "condition_seconds")
            if (row.get("status") == "completed" and row.get("evaluation_split") == "dev"
                    and all(row.get(k) == run.get(k) for k in fields)
                    and any(i.get("model_id") == "openai/whisper-small" for i in row.get("feature_identities", []))):
                matched[method] = row
                break
        if method not in matched:
            raise ValueError(f"Missing matched original small-backbone baseline {method}")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    history = run["history"]
    axes[0].plot([r["epoch"] for r in history], [r["speaker_weighted_dev_loss"] for r in history], "o-", color="#bf6930")
    axes[0].set(xticks=[r["epoch"] for r in history], xlabel="Completed training epoch",
                ylabel="Speaker-weighted development loss", ylim=(0, 2.2),
                title=f"LoRA development loss; selected epoch {run['selected_epoch']}")
    entries = [matched["D11"], matched["D27"], run]
    scores = [r["metrics"]["speaker_balanced_macro_f1"] for r in entries]
    axes[1].barh(["D11: frozen Whisper-small", "D27: frozen encoder ensemble", "D35: Whisper-small LoRA"],
                 scores, color=["#6d91a8", "#27836e", "#bf6930"])
    for index, score in enumerate(scores):
        axes[1].text(score + .015, index, f"{score:.3f}", va="center")
    axes[1].set(xlim=(0, 1), xlabel="Speaker-balanced macro-F1", title="Matched exploratory regional validation")
    axes[1].invert_yaxis()
    fig.suptitle("Adapter training completed; it did not improve the frozen ensemble\nFive self-report labels, 13 development groups, seed 42; no final test used")
    for extension in ("png", "svg"):
        fig.savefig(FOLDER / f"adaptation-summary.{extension}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print({"adaptation": run["run_id"], "baseline_run_ids": {k: v["run_id"] for k, v in matched.items()}})


if __name__ == "__main__":
    main()
