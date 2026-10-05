# Worldwide data coverage snapshot

The thirty operational targets currently comprise **0 with exact-target primary data support, 4 exploratory and 26 unsupported**. Unsupported means no qualifying benchmark has been established; it does **not** mean a population contains zero speakers. Unknown/unacquired group counts remain JSON `null`, CSV `UNKNOWN / NOT ACQUIRED`, and `?` in the inventory figure.

The primary gate remains at least 20 qualifying independent group proxies, five development and five test groups, ten usable audio minutes per label, explicit label provenance and cleared rights. Passing counts alone does not establish speaker identity, representative coverage or detector accuracy.

![Thirty-target inventory](worldwide-inventory.png)

The four exploratory targets have exact-category Common Voice self-reports: Minas Gerais, interior São Paulo, São Paulo city and Rio de Janeiro city. CV17 frozen and CV22 raw-pool account counts appear in separate columns. They share accounts/audio and must not be added. Nordestino is a broad parent, so its examples cannot establish Fortaleza, Recife or Salvador leaf support; likewise, São Paulo state and Southern Brazil do not establish their city children.

## Separate benchmark tasks

![Four benchmark support panels](benchmark-support.png)

| Frozen task | Classes | Supplied groups within this task | Clips | Interpretation |
|---|---:|---:|---:|---|
| CV17 national | 2 | 87 | 843 | Broad national varieties; not regional coverage |
| CV17 regional | 5 | 62 | 657 | Exploratory, unequal geographic scales |
| CV22 broad regional | 2 | 47 | 443 | Broad self-report categories meet data gates |
| CV22 hierarchy | 3 | 77 | 628 | Mixed resolution: two BR regions plus unspecified PT |

Each panel displays actual audited train/dev/test group and clip counts for each class, **before** training caps and labeled-group masks. Test partition counts come from committed aggregate metadata; no test audio or quality result was read. These four task totals are not independent people or additive confirmations. A primary-eligible label is a data-eligibility statement, not a model-accuracy claim. The mixed-resolution task cannot be called three comparable regional dialects.

## Overseas availability gaps

![Overseas gaps](overseas-gaps.png)

The eight overseas leaves remain unsupported by qualifying benchmarks here. PALMA interview counts, Praia profiles, PROFALA media targets and Português Falado recordings are **different units**. Their acquisition, operative rights and exported grouping gaps remain visible; published source quantities do not become acquired independent speakers. See the [full overseas source audit](../../docs/data/OVERSEAS_COVERAGE.md).

The [CORDIAL feasibility pilot](../../docs/data/CORDIAL_PILOT.md) produced two unvalidated candidate spans totaling 14.28 seconds and zero central-southern candidates. Human boundary/role QC remains unperformed. This outcome promotes no Portuguese inventory leaf, and the primary speaker/minute gates remain unchanged.

## Reproduce and inspect the source tables

```sh
PYTHONPATH=src .venv/bin/python -m ptdialect.coverage_report \
  --source-ref 2417c150f7d6c431c9179fc7809dd236efd449a1 \
  --output-dir results/coverage
```

The [reproducer](../../src/ptdialect/coverage_report.py) reads nine whitelisted **committed** taxonomy/aggregate JSON objects through `git show`. It never opens a raw manifest, audio, model or experimental quality file. [coverage-source-table.json](coverage-source-table.json) pins every input SHA256 and generator provenance. The [inventory CSV](inventory.csv), [36-row benchmark split CSV](benchmark-splits.csv), and [overseas matrix CSV](overseas-gaps.csv) expose the numeric tables. Standalone vector exports: [inventory SVG](worldwide-inventory.svg), [benchmark SVG](benchmark-support.svg), [overseas SVG](overseas-gaps.svg).

All three PNGs were visually inspected after generation. Narrow benchmark segments use complete external group triples to keep small counts legible. No source references, corpus audio or individual contributor identities are exported. Figures summarize acquisition evidence only and contain no detection-accuracy claims.
