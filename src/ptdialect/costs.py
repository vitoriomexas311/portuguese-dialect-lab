"""Provenance-backed frontend cost estimates from actual uncached events."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from .io import digest, revision, utcnow, write_json

MIN_COMPUTED = 100
COMPOSITES = {"multi_encoder": ("xlsr", "wavlm", "whisper"), "acoustic_xlsr": ("acoustic", "xlsr"),
              "multi_encoder_qwen": ("xlsr", "wavlm", "whisper", "qwen_encoder")}
UNKNOWN_STAGES = {"text_char": "actual ASR recognition/decoding cost was not measured",
                  "text_word": "actual ASR recognition/decoding cost was not measured",
                  "phone_ngram": "actual phone recognition cost was not measured",
                  "acoustic_text": "actual ASR recognition/decoding cost was not measured"}


def _positive(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def build_cost_table(events, source=None):
    """Select largest qualifying 10s uncached sample per exact identity/device.

    A small smoke or cache-hit event cannot silently become a deployment cost.
    Source events are embedded so the ignored local JSONL need not be published.
    """
    selected, rejected = {}, Counter()
    for line, event in enumerate(events, start=1):
        identity = event.get("identity", {})
        name = identity.get("feature")
        reason = None
        if event.get("synthetic") or event.get("smoke"):
            reason = "explicit_synthetic_or_smoke"
        elif identity.get("device") not in {"cpu", "mlx-metal"} or identity.get("max_seconds") != 10:
            reason = "different_device_or_duration_condition"
        elif identity.get("device") == "mlx-metal" and not (
                event.get("status") == "completed" and event.get("worker_status") == "completed"
                and _positive(event.get("metal_peak_allocated_bytes"))
                and event.get("worker_guard", {}).get("exit_code") == 0
                and event.get("worker_guard", {}).get("reason") is None):
            reason = "unverified_or_failed_mlx_metal_execution"
        elif not _positive(event.get("computed")) or event["computed"] < MIN_COMPUTED:
            reason = "cache_hits_only_or_fewer_than_100_computed_rows"
        elif not _positive(event.get("processed_audio_seconds")) or not _positive(event.get("inference_seconds")):
            reason = "missing_positive_audio_or_inference_measurement"
        elif not name:
            reason = "missing_feature_identity"
        if reason:
            rejected[reason] += 1
            continue
        candidate = {"event": event, "event_line": line, "event_digest": digest(event)}
        key = (event["computed"], event["processed_audio_seconds"], line)
        variant_key = (name, digest(identity))
        previous = selected.get(variant_key)
        if previous is None or key > previous[0]:
            selected[variant_key] = (key, candidate)
    features, variants, largest = {}, {}, {}
    for (name, identity_key), (sample_key, candidate) in sorted(selected.items()):
        event = candidate["event"]
        measured = {"estimated_rtf": event["inference_seconds"] / event["processed_audio_seconds"],
                          "computed_rows": event["computed"], "processed_audio_seconds": event["processed_audio_seconds"],
                          "inference_seconds": event["inference_seconds"],
                          "observed_model_load_seconds_excluded": event.get("model_load_seconds"),
                          "identity": event["identity"], **candidate}
        variants.setdefault(name, {})[identity_key] = measured
        if name not in largest or sample_key > largest[name]:
            largest[name] = sample_key; features[name] = measured
    table = {"generated_at": utcnow(), "code_commit": revision(), "source": source,
             "device_condition": "exact-identity CPU or verified MLX Metal; never substitute devices", "maximum_audio_seconds_condition": 10,
             "selection_policy": "per exact feature identity: largest computed row count >=100, then audio duration, then latest event line; legacy features alias chooses largest event across identities",
             "raw_event_count": len(events), "excluded_event_counts": dict(rejected), "features": features,
             "feature_variants": variants,
             "scope": "frontend inference/computation seconds per processed audio second; estimate, not full deployment latency",
             "limitations": ["Audio file read/decoding/resampling, model loading, cache serialization and classifier time are excluded.",
                             "Timed encoder call includes preprocessing/pooling performed inside that call and its first inference.",
                             "No controlled warmup, CPU isolation, thread-count or latency-distribution benchmark was recorded.",
                             "MLX Metal entries require a completed guarded worker and positive Metal allocation; synchronized worker inference includes frontend/pooling but excludes model loading and temporary waveform I/O. CPU and GPU are distinct runtime conditions.",
                             "Composite sums assume serial constituent inference on comparable audio; shared decoding optimizations are unmeasured.",
                             "Unknown ASR/phone recognition costs stay unknown; cached strings have no justified zero-cost audio frontend."]}
    table["derived_features"] = {name: feature_cost(name, table) for name in (*COMPOSITES, *UNKNOWN_STAGES)}
    return table


def feature_cost(name, table, identities=None):
    """Return {known, estimated_rtf, components, provenance, reason}.

    Unknown frontend cost must not win a near-tie on tiny cached head timings.
    Supply identities for a run comparison; name-only access is a legacy summary.
    """
    if name in UNKNOWN_STAGES:
        components = ["acoustic", "ASR recognition"] if name == "acoustic_text" else ["phone recognition" if name == "phone_ngram" else "ASR recognition"]
        return {"known": False, "estimated_rtf": None, "components": components,
                "provenance": [], "reason": UNKNOWN_STAGES[name]}
    if name in COMPOSITES:
        parts = [feature_cost(part, table, identities=identities) for part in COMPOSITES[name]]
        if not all(part["known"] for part in parts):
            return {"known": False, "estimated_rtf": None, "components": list(COMPOSITES[name]),
                    "provenance": [p for part in parts for p in part["provenance"]],
                    "reason": "one or more constituent frontend measurements unavailable"}
        return {"known": True, "estimated_rtf": sum(part["estimated_rtf"] for part in parts),
                "components": list(COMPOSITES[name]), "provenance": [p for part in parts for p in part["provenance"]],
                "reason": "sum of measured serial frontend inference estimates; excludes shared I/O and model loading"}
    measured = table.get("features", {}).get(name)
    if identities is None and len(table.get('feature_variants',{}).get(name,{}))>1:
        return {'known':False,'estimated_rtf':None,'components':[name],'provenance':[],
                'reason':'Several checkpoint/source/device identities exist; exact run identities are required'}
    if identities is not None:
        targets = [identity for identity in identities if identity.get("feature") == name]
        if not targets or len({digest(identity) for identity in targets}) != 1:
            measured = None
        else:
            target = targets[0]
            candidate = table.get("feature_variants", {}).get(name, {}).get(digest(target))
            if candidate is None and measured is not None and measured.get("identity") == target:
                candidate = measured  # Backward-compatible older cost-table schema.
            measured = candidate
    if measured is None:
        return {"known": False, "estimated_rtf": None, "components": [name], "provenance": [],
                "reason": "no qualifying uncached exact-device/10-second measurement"}
    return {"known": True, "estimated_rtf": measured["estimated_rtf"], "components": [name],
            "provenance": [{"event_line": measured["event_line"], "event_digest": measured["event_digest"],
                            "computed_rows": measured["computed_rows"], "identity": measured["identity"]}],
            "reason": "measured inference seconds divided by processed audio seconds"}


def collect_embedded_events(events, results_root):
    """Merge owned public events once; never edit the original event objects."""
    merged=list(events);seen={digest(event) for event in merged};sources={};duplicates=0
    for path in sorted(Path(results_root).rglob('*.json')):
        record=json.loads(path.read_text())
        if not isinstance(record,dict):continue
        for field in ('feature_events','calibration_feature_events'):
            marker='feature_event_log' if field=='feature_events' else 'calibration_feature_event_log'
            if not isinstance(record.get(marker),dict) or record[marker].get('schema')!=1:
                continue  # Plot source tables can use the same field name for summaries.
            embedded=record.get(field)
            if embedded is None:continue
            if not isinstance(embedded,list):
                raise ValueError('Embedded feature events must be a list: '+str(path))
            for event in embedded:
                if not isinstance(event,dict) or not isinstance(event.get('identity'),dict):
                    raise ValueError('Malformed embedded feature event: '+str(path))
                key=digest(event)
                if key in seen:duplicates+=1;continue
                seen.add(key);merged.append(event)
                sources.setdefault(str(path),[]).append({'field':field,'merged_event_line':len(merged)})
    return merged,{'owned_result_event_sources':sources,'deduplicated_embedded_events':duplicates,
                   'event_line_interpretation':'1-based merged sequence: legacy JSONL first, then unique owned events in sorted result-file order'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", default=".artifacts/features/events.jsonl")
    parser.add_argument("--output", default="results/infrastructure/feature-costs.json")
    parser.add_argument('--results',default='results',help='Saved owned event records; raw JSONL remains unchanged')
    args = parser.parse_args()
    data = Path(args.events).read_bytes()
    events = [json.loads(line) for line in data.decode().splitlines() if line.strip()]
    events,owned=collect_embedded_events(events,args.results)
    table = build_cost_table(events, {"path": args.events, "sha256": hashlib.sha256(data).hexdigest(),**owned})
    write_json(args.output, table)
    print(json.dumps({name: item["estimated_rtf"] for name, item in table["features"].items()}, indent=2))


if __name__ == "__main__":
    main()
