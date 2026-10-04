"""Development-only replay of dialect-based routes from real generic ASR runs.

Each source utterance was independently decoded by its model. Replay changes
which existing hypothesis is selected, not its words; it measures ASR quality,
not a new runtime/latency benchmark. A later frozen test remains necessary.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .asr_study import asr_metrics
from .downstream_comparison import align, compare
from .io import digest, read_jsonl, revision, utcnow, write_json, write_jsonl


def prepare(evidence_paths):
    studies, rows = {}, {}
    for path in evidence_paths:
        evidence = json.loads(Path(path).read_text())
        if (evidence.get("status") != "completed" or evidence.get("split") != "dev"
                or evidence.get("condition") != "generic" or evidence.get("task") != "transcribe"):
            raise ValueError("Route selection requires completed generic development transcription studies")
        key = evidence["run_id"]
        if key in studies:
            raise ValueError("Duplicate source ASR study")
        prediction_path = Path(evidence["private_output"]) / "predictions.jsonl"
        studies[key] = evidence
        rows[key] = read_jsonl(prediction_path)
    if len(studies) < 2:
        raise ValueError("Routing comparison requires at least two actual ASR candidates")
    first = next(iter(rows))
    rows[first], _ = align(rows[first], rows[first])
    cohort = studies[first]["benchmark_identity"]
    for key in rows:
        if studies[key]["benchmark_identity"] != cohort:
            raise ValueError("ASR source benchmark identities differ")
        rows[first], rows[key] = align(rows[first], rows[key])
    global_key = min(studies, key=lambda k: (
        studies[k]["asr_metrics"]["speaker_then_label_macro_normalized_wer"],
        studies[k]["wall_seconds"], k))
    labels = sorted({r["label"] for r in rows[first]})
    routes = {label: min(studies, key=lambda k: (
        studies[k]["asr_metrics"]["per_label"][label]["speaker_macro_normalized_wer"],
        studies[k]["wall_seconds"], k)) for label in labels}
    return studies, rows, global_key, routes


def replay(rows, global_key, routes, predictions, condition):
    source = rows[global_key]
    indices = {key: {r["id"]: r for r in value} for key, value in rows.items()}
    labels = sorted(routes)
    output, counts = [], {}
    for record in source:
        label = None
        if condition == "predicted":
            if record["id"] not in predictions:
                raise ValueError("Missing detector prediction; oracle fallback is forbidden")
            label = predictions[record["id"]]
        elif condition == "oracle":
            label = record["label"]
        elif condition == "wrong":
            if len(labels) < 2:
                raise ValueError("Wrong-route control requires at least two reference labels")
            label = labels[(labels.index(record["label"]) + 1) % len(labels)]
        elif condition != "generic":
            raise ValueError("Unknown routing condition")
        key = routes.get(label, global_key)
        selected = dict(indices[key][record["id"]], selected_asr_run_id=key,
                        routing_condition=condition)
        output.append(selected)
        counts[key] = counts.get(key, 0) + 1
    return output, counts


def run(evidence_paths, prediction_file, output, *, resamples=1000):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a new routing study output")
    studies, rows, global_key, routes = prepare(evidence_paths)
    predictions = json.loads(Path(prediction_file).read_text())
    private = Path(".artifacts/routing-studies") / output.stem
    private.mkdir(parents=True, exist_ok=False)
    result = {"created_at": utcnow(), "code_commit": revision(), "split": "dev",
              "status": "completed", "source_evidence": [str(p) for p in evidence_paths],
              "source_run_ids": list(studies), "global_asr_run_id": global_key,
              "routes": routes, "private_output": str(private),
              "detector_prediction_digest": digest(predictions), "conditions": {},
              "limitations": ["Routes and the global baseline are chosen on the same development speakers used here; adaptive selection bias is present.",
                              "Oracle and wrong-label conditions are reference-assisted controls, not deployable predictions.",
                              "Replay is valid for independent generic utterance decoding; it measures quality only, not router/model-loading latency.",
                              "Predicted unknown or abstained dialects use the selected global ASR. No missing prediction uses a reference label."]}
    for condition in ("generic", "predicted", "oracle", "wrong"):
        selected, counts = replay(rows, global_key, routes, predictions, condition)
        write_jsonl(private / f"{condition}.jsonl", selected)
        result["conditions"][condition] = {"asr_metrics": asr_metrics(selected), "route_clip_counts": counts}
        if condition != "generic":
            result["conditions"][condition]["paired_vs_global"] = compare(selected, rows[global_key], resamples=resamples)
    write_json(output, result)
    print(json.dumps({"output": str(output), "global": global_key, "routes": routes,
                      "wer": {k: v["asr_metrics"]["speaker_then_label_macro_normalized_wer"]
                              for k, v in result["conditions"].items()}}, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", nargs="+", type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resamples", type=int, default=1000)
    args = parser.parse_args()
    run(args.evidence, args.predictions, args.output, resamples=args.resamples)


if __name__ == "__main__":
    main()
