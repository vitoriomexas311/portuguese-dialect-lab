# Active learning with the actual D27 detector

This is an adaptive extension of the retrospective label-reveal study. It is
declared before its corpus results. It adds no detector method ID: D27 remains
the three-encoder equal-probability ensemble. The original simulator, command
defaults, output names and earlier Whisper-linear curves remain unchanged.
A synthetic six-strategy golden fixture was committed before the extension;
it checks behavioral compatibility, not corpus accuracy.

## Detector and acquisition

At every round, `methods.make_estimator('D27', n_classes, seed)` fits three
independent StandardScaler → balanced logistic-regression heads, C=1 and
max_iter=400, on the revealed training clips. Inputs are XLS-R mean/std
(2,048), WavLM mean/std (1,536) and Whisper-small mean/std (1,536). Their
probabilities receive equal weight. Evaluation and acquisition use this actual
vote on raw block inputs. The legacy simulator instead fits one scaled
logistic head with max_iter=1,000 on its selected feature representation.

The six policies remain random, entropy, margin, core-set, committee and
BADGE. Entropy and margin use the ensemble posterior. Committee now measures
Jensen–Shannon disagreement among the **three actual encoder heads**; the old
policy used three same-representation classifiers with C=.1/1/10. This changes
the committee definition and representation together, so their comparison is
not an isolated committee ablation.

For distances, a separate StandardScaler fits only the currently revealed
training vectors and transforms the concatenation. Core-set uses the existing
farthest-first implementation. BADGE uses the ensemble posterior residual
times a fixed random projection of this concatenated geometry: it is an
**ensemble-posterior geometry proxy**, not the exact gradient of the
three-head loss. Its existing limit of 100 k-means++ centers is retained.
These adaptations are inspired by [BADGE](https://arxiv.org/abs/1906.03671)
and [core-set selection](https://arxiv.org/abs/1708.00489); neither is claimed
to reproduce those papers faithfully.

## Matched label-reveal protocol

Use seeds 17, 42 and 73; each seed gives all six policies the same initial
speaker groups. Train/dev balanced subsets retain the existing caps of
150/50 clips per class and subset seed 42. All candidate training groups enter
the simulated pool; this differs from the 80%-labeled static screening task.
The initial seed deliberately includes a randomly chosen group from every
class using existing labels. This **oracle-assisted class coverage** is
disclosed, rather than represented as live annotation. Acquisition receives
only revealed labels; dev labels enter scoring, and sealed test clips never
enter feature extraction or acquisition.

There are five evaluations: approximately 10%, 20%, 30%, 40% and 50% of the
candidate audio budget. Queries reveal whole speaker groups and charge all
retained audio from each group once, with each clip capped at ten seconds.
Indivisible groups can overshoot the initial target or prevent a later target
from being reached. Plot actual seconds and report each seed's initial set;
do not imply equal realized budgets across seeds. The original speaker-balanced
utterance F1 and realized-budget AULC remain the scoring units. This simulation
does not measure annotator effort, new human labels, or live adaptation.

## Cache-only resource contract

`active_fusion.cached_multi_features` denies `_FrozenEncoder`, audio reading
and the MLX worker entry point for the entire feature call. Only inside those
guards, the shared model lock is replaced by a no-op so immutable cached
reads can coexist with the coordinator's exclusive neural-model job. A cache
miss raises; there is no feature-computation fallback. The guard requires
all-hit events for all three current model identities, finite 5,120-wide
features, a ten-second/16 kHz condition, immutable model pins and source hashes.
Any blocked preflight writes an explicit failure record and no learning curve.

The new branch uses [per-run event ownership](feature-event-ownership.md),
so a concurrent process's global event writes cannot enter its preflight
audit. It never merges its owned events into the shared log.

Each new result records actual feature events/identities, source hashes,
package versions, fitting thread environment, candidate/evaluation digests,
and per-round revealed-training digests. Files go to the separate
`results/active/<benchmark-prefix>-multi_encoder-D27/` directory. Historical
Whisper curves and graphs are not overwritten. Failed strategies remain
failed records rather than zero-valued accuracy points.

After code integration and coordinator allocation, reproduce from repository
root with the existing caches and one BLAS thread:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m ptdialect.cli active .artifacts/data/benchmark.jsonl --feature multi_encoder --detector-method D27
```

For the separately reported exploratory regional cohort, substitute
`.artifacts/data/benchmark-regional.jsonl` and add `--allow-exploratory`.
There are no corpus results from this extension at protocol publication.

The allocated execution controller is `python -m ptdialect.active_d27_study
--mode national|fine --evidence <new-json-path>`. It requires one-thread CPU
and offline environment variables, pins the three revisions from the committed
original national D38 screening record, and forbids latest-revision lookup.
Each cohort runs in a child process with a 600-second/10-GiB external guard.
The controller checks all 18 result records against the legacy initial groups,
evaluation IDs, labels and audio pool; all three encoder events must contain
only cache hits. It preserves and explicitly finalizes any owned `running`
record if the worker terminates. It never calls the global report generator
or appends owned feature events back to the global log.
