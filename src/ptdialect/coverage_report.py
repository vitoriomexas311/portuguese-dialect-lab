"""Coverage figures from committed taxonomy/aggregate audits only; no audio/scores."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import textwrap

SOURCE_REF = "2417c150f7d6c431c9179fc7809dd236efd449a1"
INPUTS = {
    "taxonomy": "configs/taxonomy.v0.1.json",
    "national": "results/data/benchmark.json",
    "regional5": "results/data/benchmark-regional.json",
    "broad22": "results/data/benchmark-regional22.json",
    "hierarchy22": "results/data/benchmark-hierarchy22.json",
    "cv22_raw": "results/data/common-voice22-acquisition-audit.json",
    "overseas": "results/data/overseas-source-audit.json",
    "overlap": "results/data/cohort-overlap.json",
    "cordial": "results/data/cordial-pilot.json",
}
STATUS_COLORS = {"supported": "#287D63", "exploratory": "#E8AA39", "unsupported": "#DCE1E7"}
SPLIT_COLORS = {"train": "#35679A", "dev": "#E7AE46", "test": "#87949F"}


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def load_sources(root: Path, source_ref: str):
    """git-show prevents uncommitted/raw inputs from silently entering reports."""
    commit = _git(root, "rev-parse", source_ref + "^{commit}")
    sources, provenance = {}, {}
    for key, path in INPUTS.items():
        raw = subprocess.check_output(["git", "-C", str(root), "show", f"{commit}:{path}"])
        sources[key] = json.loads(raw)
        provenance[key] = {"path": path, "sha256": hashlib.sha256(raw).hexdigest()}
    return sources, {"source_commit": commit, "inputs": provenance,
                     "policy": "Only git-show of these committed taxonomy/aggregate JSON files; no raw manifests, audio, model or quality-score inputs."}


def _display(name: str) -> str:
    return name.split(" (")[0].replace(" speech", "").replace("regional research target", "")


def build_tables(sources: dict, provenance: dict) -> dict:
    taxonomy = sources["taxonomy"]
    assert len(taxonomy["targets"]) == 30
    assert len({row["id"] for row in taxonomy["targets"]}) == 30
    fine17 = sources["regional5"]["labels"]
    fine22 = sources["cv22_raw"]["tracks"]["fine"]["labels"]
    inventory = []
    for target in taxonomy["targets"]:
        identifier = target["id"]
        assert target["status"] in {"unsupported", "exploratory"}, "Review any new supported claim against exact-leaf primary evidence"
        status = target["status"]
        cv17 = fine17.get(identifier)
        cv22 = fine22.get(identifier)
        if status == "exploratory":
            assert cv17 and not cv17["primary_eligible"], "Exploratory target must have exact-ID frozen evidence"
        branch = "Brazil" if identifier.startswith("pt-BR-") else ("Portugal" if identifier.startswith("pt-PT-") else "Overseas")
        inventory.append({"target_id": identifier, "name": target["name"], "display_name": _display(target["name"]),
            "branch": branch, "level": target["level"], "parent": target["parent"], "status": status,
            "cv17_frozen_groups": cv17["speakers"] if cv17 else None,
            "cv22_raw_pool_groups": cv22["speakers"] if cv22 else None,
            "speaker_support_state": "measured_corpus_account_groups" if cv17 else "unknown_or_not_acquired_for_exact_target",
            "primary_supported": False,
            "scope_note": target.get("note", "Exact target only; parent labels cannot establish this leaf"),
            "evidence": [INPUTS[k] for k, item in [("regional5", cv17), ("cv22_raw", cv22)] if item]})
    assert sum(r["status"] == "exploratory" for r in inventory) == 4
    assert all(r["cv17_frozen_groups"] is None for r in inventory if r["status"] == "unsupported")

    names = {r["id"]: _display(r["name"]) for r in taxonomy["targets"] + taxonomy["parents"]}
    names.update({"pt-BR-nordeste": "Northeast (broad)",
                  "pt-BR-sao_paulo_state_self_report": "São Paulo state (broad)",
                  "pt-BR-south_self_report": "Southern Brazil (broad)",
                  "pt-PT-unspecified": "Portugal (region unspecified)"})
    panels = []
    for key, title, scope in [
        ("national", "CV17 · Two national varieties", "Primary-eligible broad labels; not regional leaves"),
        ("regional5", "CV17 · Five regional categories", "Exploratory; unequal geographic scales"),
        ("broad22", "CV22 · Two broad Brazilian regions", "Primary-eligible broad self-report categories"),
        ("hierarchy22", "CV22 · Mixed-resolution hierarchy", "Exploratory task: two BR regions + unspecified PT"),
    ]:
        data = sources[key]
        rows = []
        for label, item in data["labels"].items():
            split_counts = {split: {metric: item["splits"][split][metric] for metric in ["speakers", "clips"]}
                            for split in ["train", "dev", "test"]}
            assert sum(x["speakers"] for x in split_counts.values()) == item["speakers"]
            rows.append({"label": label, "name": names[label], "groups": item["speakers"],
                "primary_data_eligible": item["primary_eligible"], "minutes_10s_condition": item["minutes_10s_condition"],
                "splits": split_counts, "label_level": item["level"], "label_provenance": item["label_provenance"]})
        panels.append({"key": key, "title": title, "scope": scope, "audit": INPUTS[key],
                       "manifest_digest": data["manifest_digest"], "rows": rows})
    assert [len(p["rows"]) for p in panels] == [2, 5, 2, 3]

    audited = {r["id"]: r for r in sources["overseas"]["sources"]}
    overseas = []
    definitions = [
        ("pt-AO", "palma", "Angola", "PALMA · Luanda", "58 interviews", "Public audio export unverified", "Dataset terms unverified", "Codes described; actual export unverified"),
        ("pt-MZ", "palma", "Mozambique", "PALMA · Maputo", "70 interviews", "Public audio export unverified", "Dataset terms unverified", "Codes described; actual export unverified"),
        ("pt-CV", "clul-cape-verde", None, "CLUL · Praia", "30 profiles", "Official audio ZIP; not acquired", "Reuse terms unverified", "Profile-to-audio linkage unverified"),
        ("pt-GW", "profala-overseas", "Guinea-Bissau", "PROFALA · migrant cohort", "20 media targets", "Indexed media; not acquired", "Reuse terms unverified", "Media targets are not verified speakers"),
        ("pt-ST", "palma", "São Tomé and Príncipe", "PALMA · urban São Tomé", "77 interviews", "Public audio export unverified", "Dataset terms unverified", "Príncipe coverage not established"),
        ("pt-TL", "profala-overseas", "Timor-Leste", "PROFALA · migrant cohort", "17 media targets", "Indexed media; not acquired", "Reuse terms unverified", "Independent habitual groups unverified"),
        ("pt-IN", "portugues-falado-worldwide", "Goa", "Português Falado", "3 recordings", "Official archive; not acquired", "MIT/noncommercial metadata conflict", "Exact speaker count unknown"),
        ("pt-MO", "portugues-falado-worldwide", "Macau", "Português Falado", "5 recordings", "Official archive; not acquired", "MIT/noncommercial metadata conflict", "Learner cohort excluded; community groups unknown"),
    ]
    for identifier, source_id, region, lead, potential, audio, rights, grouping in definitions:
        source = audited[source_id]
        if source_id == "palma":
            quantity = source["reported_interviews"][region]
            hours = source["reported_hours"][region]
            quantity_type = "published_interviews_not_audited_usable_groups"
        elif source_id == "clul-cape-verde":
            quantity, hours, quantity_type = source["reported_speaker_profiles"], None, "published_profiles_not_audited_usable_groups"
        elif source_id == "profala-overseas":
            quantity = source["current_audio_index_counts"][region]["unique_media_targets"]
            hours, quantity_type = None, "indexed_media_targets_not_verified_speakers"
        else:
            quantity = source["reported_recordings_by_overseas_region"][region]
            hours, quantity_type = None, "recordings_not_verified_speakers"
        assert potential.startswith(str(quantity)), "Displayed quantity must match committed audit"
        overseas.append({"target_id": identifier, "name": names[identifier], "lead": lead,
            "published_or_indexed_quantity": quantity, "quantity_type": quantity_type,
            "published_hours": hours, "potential_display": potential,
            "acquired_qualifying_groups": None, "audio_gap": audio, "rights_gap": rights, "grouping_gap": grouping,
            "source_id": source_id, "source_urls": source["urls"],
            "source_rights_verbatim_audit": source["rights"], "source_audio_verbatim_audit": source["audio"],
            "status": "unsupported_no_qualifying_benchmark_established"})
    pilot = sources["cordial"]
    return {"provenance": provenance, "taxonomy_version": taxonomy["version"],
        "status_definition": {"supported": "Exact operational target with qualifying primary data; no accuracy claim",
                              "exploratory": "Acquired exact-category corpus labels; insufficient primary eligibility",
                              "unsupported": "No qualifying exact-target benchmark established; not a measured zero-speaker population"},
        "status_counts": {key: sum(row["status"] == key for row in inventory) for key in STATUS_COLORS},
        "inventory": inventory, "benchmark_panels": panels, "overseas_gaps": overseas,
        "nonadditivity": {"policy": "Never add CV17/CV22 groups or related benchmark totals; shared accounts/audio and different scopes remain separate.",
                          "audited_pairwise_overlaps": [{k: row[k] for k in ["left", "right", "clip_ids", "cv_clients"]}
                              for row in sources["overlap"]["nonzero_pairwise_overlap_counts"]
                              if row["left"].endswith("frozen") and row["right"].endswith("frozen")]},
        "cordial_pilot": {"machine_candidate_spans": pilot["alignment"]["candidate_spans"],
                          "candidate_seconds": pilot["alignment"]["candidate_seconds"],
                          "central_southern_candidate_spans": pilot["alignment"]["group_aggregates"]["pt-PT-cintra-central-southern"]["candidate_spans"],
                          "human_QC": pilot["human_boundary_role_QC"], "primary_data": pilot["primary_data"],
                          "promotes_any_inventory_target": False},
        "quality_scores_read_or_claimed": False, "raw_audio_or_manifests_read": False}


def _csv(path: Path, rows: list[dict], fields: list[str]):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("UNKNOWN / NOT ACQUIRED" if row.get(k) is None else row.get(k)) for k in fields})


def export_tables(output: Path, data: dict):
    output.mkdir(parents=True, exist_ok=True)
    (output / "coverage-source-table.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    _csv(output / "inventory.csv", data["inventory"], ["target_id", "name", "branch", "status", "cv17_frozen_groups", "cv22_raw_pool_groups", "speaker_support_state", "scope_note"])
    split_rows = [{"benchmark": panel["key"], "label": row["label"], "name": row["name"], "split": split,
                   "groups": counts["speakers"], "clips": counts["clips"], "primary_data_eligible": row["primary_data_eligible"]}
                  for panel in data["benchmark_panels"] for row in panel["rows"] for split, counts in row["splits"].items()]
    _csv(output / "benchmark-splits.csv", split_rows, ["benchmark", "label", "name", "split", "groups", "clips", "primary_data_eligible"])
    _csv(output / "overseas-gaps.csv", data["overseas_gaps"], ["target_id", "name", "lead", "published_or_indexed_quantity", "quantity_type", "published_hours", "acquired_qualifying_groups", "audio_gap", "rights_gap", "grouping_gap"])


def _wrap(value, width):
    return "\n".join(textwrap.wrap(str(value), width=width, break_long_words=False, break_on_hyphens=False))


def _save(fig, output: Path, stem: str):
    fig.savefig(output / (stem + ".png"), dpi=180, facecolor="white", bbox_inches="tight")
    fig.savefig(output / (stem + ".svg"), facecolor="white", bbox_inches="tight", metadata={"Date": None})
    # Matplotlib's path formatting includes harmless trailing spaces. Normalize
    # text exports so ordinary repository whitespace checks remain useful.
    vector = output / (stem + ".svg")
    vector.write_text("\n".join(line.rstrip() for line in vector.read_text().splitlines()) + "\n")


def plot_figures(output: Path, data: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "svg.fonttype": "none", "svg.hashsalt": "ptdialect-coverage-v1",
                         "axes.spines.top": False, "axes.spines.right": False})

    fig, axes = plt.subplots(1, 3, figsize=(19, 10))
    for ax, branch in zip(axes, ["Brazil", "Portugal", "Overseas"]):
        rows = [r for r in data["inventory"] if r["branch"] == branch]
        values = [[_wrap(r["display_name"], 28), r["status"].capitalize(),
                   "?" if r["cv17_frozen_groups"] is None else str(r["cv17_frozen_groups"]),
                   "?" if r["cv22_raw_pool_groups"] is None else str(r["cv22_raw_pool_groups"])] for r in rows]
        ax.axis("off"); ax.set_title(f"{branch} · {len(rows)} operational targets", loc="left", fontweight="bold", pad=18)
        table = ax.table(cellText=values, colLabels=["Exact operational target", "Data status", "CV17\nfrozen", "CV22\nraw"],
                         colWidths=[.55, .25, .10, .10], cellLoc="left", bbox=[0, 1 - (len(rows) + 1) / 13, 1, (len(rows) + 1) / 13])
        table.auto_set_font_size(False); table.set_fontsize(10.5)
        for (row, col), cell in table.get_celld().items():
            cell.set_edgecolor("#FFFFFF"); cell.PAD = .08
            if row == 0:
                cell.set_facecolor("#E8EDF2"); cell.get_text().set_fontweight("bold")
            else:
                cell.set_facecolor("#F4F6F8" if row % 2 else "#FFFFFF")
                if col == 1:
                    cell.set_facecolor(STATUS_COLORS[rows[row - 1]["status"]])
                if col >= 2:
                    cell.get_text().set_ha("center")
    counts = data["status_counts"]
    fig.suptitle("Thirty-target Portuguese coverage inventory", x=.03, ha="left", y=.99, fontsize=21, fontweight="bold")
    fig.text(.03, .94, f"Primary-supported {counts['supported']}   |   Exploratory {counts['exploratory']}   |   Unsupported {counts['unsupported']}     ·     Data coverage, not model accuracy", fontsize=13)
    fig.text(.03, .055, "? = exact-target speaker support not acquired or not established; this is not measured zero. Counts are supplied contributor groups.", fontsize=12)
    fig.text(.03, .025, "CV17 frozen and CV22 raw counts are separate, overlapping versions: never add them. Broad parent/national labels do not prove city or island coverage.", fontsize=11)
    fig.subplots_adjust(top=.86, bottom=.12, left=.03, right=.98, wspace=.08)
    _save(fig, output, "worldwide-inventory"); plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(18, 11))
    for ax, panel in zip(axes.flat, data["benchmark_panels"]):
        rows = panel["rows"]
        y = list(range(len(rows)))
        left = [0] * len(rows)
        for split in ["train", "dev", "test"]:
            values = [r["splits"][split]["speakers"] for r in rows]
            ax.barh(y, values, left=left, height=.58, color=SPLIT_COLORS[split], label=split)
            for position, count, offset in zip(y, values, left):
                if count >= 4:
                    ax.text(offset + count / 2, position, str(count), ha="center", va="center", fontsize=11,
                            color="white" if split != "dev" else "#172B3B", fontweight="bold")
            left = [a + b for a, b in zip(left, values)]
        for position, row in zip(y, rows):
            clips = "/".join(str(row["splits"][s]["clips"]) for s in ["train", "dev", "test"])
            groups = "/".join(str(row["splits"][s]["speakers"]) for s in ["train", "dev", "test"])
            ax.text(61, position, f"groups {groups} (total {row['groups']})\nclips {clips}", va="center", fontsize=10.5)
        ax.set_yticks(y, [_wrap(r["name"], 25) for r in rows], fontsize=11)
        ax.invert_yaxis(); ax.set_xlim(0, 94); ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
        ax.set_xlabel("Contributor account groups", fontsize=11)
        ax.set_title(panel["title"], loc="left", fontsize=14, fontweight="bold", pad=30)
        ax.text(0, 1.03, panel["scope"], transform=ax.transAxes, fontsize=10.5)
        ax.spines["right"].set_visible(False); ax.spines["left"].set_visible(False)
        ax.grid(axis="x", alpha=.13); ax.set_axisbelow(True)
    fig.suptitle("Four frozen benchmark tasks · keep their scopes separate", fontsize=21, fontweight="bold", y=.99)
    fig.legend(handles=[Patch(color=SPLIT_COLORS[s], label=s.capitalize()) for s in ["train", "dev", "test"]], loc="upper center", bbox_to_anchor=(.5, .96), ncol=3, frameon=False)
    fig.text(.03, .035, "Full frozen partitions before training caps/group masks. Clip counts at right are train/dev/test. Test counts are metadata, not test quality.", fontsize=11)
    fig.text(.03, .012, "Panels share accounts/audio across versions and tasks; totals are not independent people or additive confirmations. All labels retain corpus self-report provenance.", fontsize=11)
    fig.subplots_adjust(top=.85, bottom=.12, left=.17, right=.97, wspace=.65, hspace=.65)
    _save(fig, output, "benchmark-support"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(20, 11)); ax.axis("off")
    rows = data["overseas_gaps"]
    values = [[_wrap(r["name"], 18), _wrap(r["lead"], 21), _wrap(r["potential_display"], 18),
               _wrap(r["audio_gap"], 24), _wrap(r["rights_gap"], 23), _wrap(r["grouping_gap"], 28)] for r in rows]
    table = ax.table(cellText=values, colLabels=["Operational target", "Audited lead", "Published / indexed\n(not acquired groups)", "Audio availability", "Rights gap", "Grouping / scope gap"],
                     colWidths=[.14, .16, .14, .18, .17, .21], cellLoc="left", bbox=[0, .06, 1, .86])
    table.auto_set_font_size(False); table.set_fontsize(11)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("white"); cell.PAD = .08
        cell.set_facecolor("#E8EDF2" if row == 0 else ("#F2F5F8" if row % 2 else "white"))
        if row == 0: cell.get_text().set_fontweight("bold")
        if row > 0 and col >= 3: cell.set_facecolor("#FFF4DD" if row % 2 else "#FFF9EF")
    fig.suptitle("Eight overseas targets · source leads are not acquired benchmark coverage", fontsize=21, fontweight="bold", y=.98)
    fig.text(.03, .915, "Every target remains unsupported by a qualifying benchmark here. Interview/profile/media counts are different units; unknown usable groups are never shown as zero.", fontsize=12)
    fig.text(.03, .055, "Curated habitual Portuguese L1/primary/L2 varieties remain in scope; learner cohorts and Portuguese-based creoles cannot fill missing leaves.", fontsize=11)
    cordial = data["cordial_pilot"]
    fig.text(.03, .025, f"CORDIAL pilot: {cordial['machine_candidate_spans']} unvalidated spans, {cordial['central_southern_candidate_spans']} central-southern candidates; human role/boundary QC pending. No Portuguese leaf is promoted.", fontsize=11)
    fig.subplots_adjust(top=.88, bottom=.09, left=.03, right=.98)
    _save(fig, output, "overseas-gaps"); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-ref", default=SOURCE_REF)
    parser.add_argument("--output-dir", type=Path, default=Path("results/coverage"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    sources, provenance = load_sources(root, args.source_ref)
    provenance["generator_commit"] = _git(root, "rev-parse", "HEAD")
    provenance["generator_file_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    data = build_tables(sources, provenance)
    export_tables(args.output_dir, data)
    plot_figures(args.output_dir, data)
    print(json.dumps({"source_commit": provenance["source_commit"], "status_counts": data["status_counts"],
                      "inventory_targets": len(data["inventory"]), "benchmark_classes": [len(p["rows"]) for p in data["benchmark_panels"]],
                      "overseas_targets": len(data["overseas_gaps"]), "output": str(args.output_dir), "audio_or_scores_read": False}, indent=2))


if __name__ == "__main__":
    main()
