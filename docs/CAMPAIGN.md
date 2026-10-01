# Campaign 001: preregistration

Authorized 2026-12-01. Goal activated 2026-12-01T17:01:18Z. Deadline 2026-12-02T05:01:18Z (12 elapsed hours). Local Apple M1, 16 GB unified memory; paid-compute budget USD 0. Detection is primary, ASR second, English translation third.

Target 30 documented detector configurations across distinct families. Complete as many valid experiments as the audited data and deadline permit; never count failed or unrun work as completed. The deliverable is the best measured method on explicitly supported labels, not a universal optimum or guaranteed 30-dialect accuracy.

## Decisions

- Private personal repository vitoriomexas311/portuguese-dialect-lab.
- Worldwide hierarchical research inventory of about 30 defensible varieties, with evaluated/exploratory/unsupported status.
- Existing verified corpus labels; active learning is a hidden-label retrospective simulation.
- Accuracy first. Research-restricted resources may be audited and used only where permissions support the use, with a separate track from permissive-resource recommendations.
- Primary eligibility: at least 20 independent speakers per label, at least five dev and five test speakers, and ten usable audio minutes per label. Insufficient labels remain exploratory. Fewer than two eligible labels means no primary benchmark claim.
- Group split by speaker plus original session before segmentation; hold test out until selection. Screen with a common 10-second condition. Finalists also get 3/30-second tests where feasible.
- Primary metric speaker-balanced macro-F1 with abstentions counted as errors. Validation differences below 0.005 favor lower latency. Finalist intervals: 1,000 speaker-cluster bootstrap samples.
- Active learning: random, entropy, margin, core-set, committee, BADGE. Seeds 17/42/73; common initial 10% duration and four additional 10% batches. Query training pool only.
- Generic/predicted/oracle dialect downstream conditions. English accuracy requires independent human references.

## Timeline and adaptive limits

0–0.5h scaffold; 0.5–2h data and audit; 2–3.5h throughput probes and cached features; 3.5–6.5h D01–D30; 6.5–9h active learning and finalists; 9–10h ASR; 10–10.5h translation; 10.5–12h frozen-test evaluation, figures, reproduction, and handoff. Initial classifier fit cap five minutes; finalist cap twenty minutes. The coordinator records justified schedule adjustments. No new job may consume the final reporting reserve.

One large model at a time. Checkpoint every experiment, commit code before measured runs, and commit evidence afterward. Cache feature extraction once per model/config/audio identity. Prefer smaller common screening sets over unequal comparisons. Record failures, inaccessible sources, source-label confounds, and missing coverage explicitly.
