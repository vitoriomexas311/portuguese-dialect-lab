"""Describe actual labeled training context before source-aware comparisons."""
from collections import defaultdict

from .benchmark import DataError


def training_sources(records, *, require_crossed=False):
    cells = defaultdict(list)
    missing = 0
    for row in records:
        source = row.get("source") or row.get("dataset")
        if not source:
            missing += 1
            continue
        cells[(str(source), row["label"])].append(row)
    sources = sorted({key[0] for key in cells})
    labels = sorted({r["label"] for r in records})
    absent = [(s, label) for s in sources for label in labels if (s, label) not in cells]
    if require_crossed and (missing or len(sources) < 2 or absent):
        raise DataError("Source-aware cohort requires complete genuine metadata, multiple sources and every source×label training cell")
    return {"missing_source_rows": missing, "source_count": len(sources),
            "every_source_label_cell_present": not missing and not absent,
            "cells": [{"source": source, "label": label, "clips": len(rows),
                       "speaker_groups": len({r["speaker_id"] for r in rows})}
                      for (source, label), rows in sorted(cells.items())],
            "interpretation": "Supplied source metadata and contributor grouping proxies, not inferred identity; source is context for declared training objectives only"}
