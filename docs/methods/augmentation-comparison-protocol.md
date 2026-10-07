# Matched full-label TRAIN-augmentation comparison, before scores

This extension uses the separately [constructed683-row TRAIN-only view](../data/CV22_TRAINPLUS_V1.md). It is preparation only: no model allocation, shortlist, development score or test execution is created by this declaration. The future committed original shortlist/full-label plan is authoritative, after all medium/D38 .8 screening is complete. Never create another C/checkpoint/model recipe from augmentation results.

Require the committed base full-label plan, original selection/source recipes, construction evidence and unchanged original/augmented manifests. Recheck the exact original657-record byte prefix, output SHA-256, source benchmark identities and unchanged non-TRAIN rows. Build the standard seed42/cap10000 populations with **labeled_fraction1.0 on both original416 and augmented442 training rows**. Both use the identical142 full-development records in identical runner order. No .8 mask is recomputed for the augmented data. Save labeled/group/audio costs, all ordered digests and private raw-ID indices; held-out test metadata may be compared for identity/isolation, never decoded or scored here.

The three recipes are copied only from the committed original full-label plan. Reuse each exact committed original1.0 full-development result after the base .8/1.0 stage has completed; verify method/C/checkpoint/pins/helper and training/evaluation digests. Those are the original baselines, not old capped screening values. Then execute exactly three augmented1.0 jobs through the existing runner/feature dispatcher, with same seed42/ten-second condition, bootstrap0, fit cap300s and frozen parameters. Default is strict cache-only, blocking encoder/audio/Qwen launches. A cache-miss job needs separate explicit allocation/tag and outer time/RSS supervision. No model job is authorized while another controller owns the model slot.

The augmentation's direct data-effect comparison is original1.0 versus augmented1.0 for each fixed recipe. The original .8 stage stays a separate label-budget condition. Before any global detector test, a final development-only deployment choice may rank all **nine predeclared variants**: original.8, original1.0 and augmented1.0 for each of three recipes, on the same full-development IDs. Apply the original<.005 macro-F1 qualified exact-identity inference-cost rule; unknown cost cannot win a speed tie. Use the same fixed source-screen head estimate per recipe and require identical feature identities across its variants. At equal cost use higher score; exact ties follow original shortlist order, smaller budget, then original data before augmented data. Report all candidates and costs, without a significance/generalization claim.

Require the base deployment-choice and its two budget freeze files to be committed and preserve them and the original primary .8 selection byte-for-byte. Write a new final deployment-choice record and one separate standard-compatible test selection for the chosen data/budget. If augmentation wins, this selection must use the new683-record identity and **1.0 labels**, never the original selection's identity or an untested augmented .8 mask. If original data wins, retain its selected .8/1.0 condition. Both original label-budget freezes remain available independently. Use natural3/10-second conditions, seeds17/42/73, cap10000 and bootstrap1000 for later separately authorized frozen testing. All cohort/final freeze files must be committed before any test; this helper has no test command and blocks adaptive stages after any detector test record exists.

The original99 test examples are shared, not an independent second test benchmark. Additional14 accounts/26clips supply only2.39 cropped minutes and often one clip per account. Account proxies, source self-report, read prompts, related-release nuisance, sparse2/3-group dev/test support and missing overseas targets remain. No primary method/class count increases, accuracy gain is not promised, and a beneficial development point estimate can reflect reused small-data selection.

Future commands (after the referenced base plan/results exist and are committed):

```sh
PYTHONPATH=src .venv/bin/python -m ptdialect.augmentation_study plan results/full-label/BASE_HASH/plan.json
# Review and commit the generated results/augmentation/BASE_HASH/plan.json first.
PYTHONPATH=src .venv/bin/python -m ptdialect.augmentation_study run results/augmentation/BASE_HASH/plan.json
# Cache misses additionally require --allow-encoder --allocated-model --allocation-tag ACTUAL_ALLOCATION
PYTHONPATH=src .venv/bin/python -m ptdialect.augmentation_study freeze results/augmentation/BASE_HASH/plan.json
```

Owned run/checkpoint and final freeze outputs commit granularly by default; `--no-commit` leaves a review artifact and does not permit testing uncommitted selections. Base pipelines, methods registry, encoders, decoder and original datasets are not edited.
