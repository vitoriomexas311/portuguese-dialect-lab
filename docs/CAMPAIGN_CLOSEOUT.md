# Campaign 001 closeout

The planned scientific stages are complete. Work started at **2026-12-01 17:01:18 UTC**; the last reserved evaluation and cached finalist comparison finished by approximately **2026-12-02 01:42 UTC**. Final reporting and delivery checks followed, bringing the campaign to about nine elapsed hours, within its twelve-hour ceiling. No paid GPU, model API, cloud-compute purchase or external annotation service was used. Computation ran locally on the Apple M1; no production app service was operated.

**Recognition of all thirty Portuguese dialect targets was not achieved.** The audited inventory still has zero exact targets meeting the primary data gate, four with exploratory support and twenty-six unsupported. The country-level BR/PT and broad regional benchmarks are related tasks, not substitutes for that inventory. Corpus self-reports and supplied contributor accounts are not expert dialect adjudications or verified unique people.

## What completed

- Thirty primary configurations D01–D30 and eight supplemental configurations D31–D38 have measured evidence on their declared tasks. They span shared families and checkpoints; they are not thirty-eight independent foundation models.
- Seventy-two retrospective active-learning simulations used existing labels, six strategies and three seeds across two representations and two cohorts. They created no new human annotations. Regional gains were small, unstable or absent; oracle class-covered initialization and annotation-cost proxies remain explicit limitations.
- All ninety-six frozen canonical detector test fits completed. Twenty-seven requested thirty-second cells remain unavailable because suitable natural-duration test recordings were absent. Padding or concatenation did not manufacture those measurements.
- Five actual generic ASR candidates were measured on both DEV cohorts, followed by six prompt controls, routing diagnostics and two held-out policy comparisons.
- Three English mechanisms completed their development comparison and the same hundred-clip human-reference test. All three hundred translations were retained. Selection was frozen before test access.
- The chosen detector completed all eight hundred and thirty reserved VoxForge clips. A separate comparison reused all four encoder caches to evaluate the three original finalists at a matched training budget without another encoder run, fitting or recalibration.
- The exported experimental pipeline processed one predetermined continuous sixty-five-second recording in three consecutive chunks. This verifies execution, identities and coverage; it supplies no accuracy reference.
- The same **427 implementation checks** passed in the working environment and a fresh offline installation with all **65 locked dependency versions** verified. Repeating this suite does not create 854 independent checks or model-quality measurements.

## Findings that affect use

The selected national detector reached closed-set test macro-F1 **0.898**. Its reserved external result was **0.930**, but that challenge has only two Portugal-labeled accounts. The five-label fine-region model reached **0.464**, and both regional deployment policies abstained on every test clip under their fixed confidence rules. These results support scoped research conclusions, not a reliable thirty-dialect product.

Dialect routing improved a development point estimate but **worsened held-out national ASR**: normalized account/label-macro WER **8.46%**, versus **5.42%** for global Whisper large-v3. The frozen route remains visible in the experimental export; no test-driven switch silently replaced it. The separate five-region generic Parakeet policy scored **11.99%** on its own held-out cohort.

DEV-selected OPUS scored **chrF++ 69.43 / BLEU 50.38** on the hundred-clip English test. Direct Whisper had a higher chrF++ point estimate, **71.33**, but the paired difference was inconclusive. The other chrF++ comparison was also inconclusive; the secondary OPUS-versus-Qwen BLEU interval was positive. These reference metrics are not percentages of semantically perfect translations. No universal winner or test-based reselection is claimed.

## Review and continuation

Start with the [research handoff](../results/FINAL_REPORT.md), [selected detector results](../results/selected-detectors/README.md), [external comparison](../results/external-final.v2/README.md), [ASR findings](../results/asr-final/README.md) and [English comparison](../results/english-final/README.md). The [completion ledger](../results/completion-ledger/README.md) separates record types, failures, simulations, wrappers, copied metadata and unclassified schemas. Figure inventories include preserved layout versions and diagnostics; those are not additional models or experiments.

The [checked pipeline guide](downstream/composite-pipeline.md) gives the actual frozen policy and commands. One initial detector window selects the ASR route for the recording. Mixed-dialect conversations, general language rejection, word alignment and long-audio accuracy remain unvalidated. [Functional evidence](../results/functional-pipeline/README.md) must not fill the unavailable thirty-second accuracy cells.

Further progress toward the worldwide target needs authorized, independently grouped community speech and defensible labels, including unsupported African and Asian varieties. The [source audit](data/SOURCE_AUDIT.md) and [overseas leads](data/OVERSEAS_COVERAGE.md) identify concrete access, grouping, rights and coverage gaps. A later policy informed by these held-out results needs a fresh independent evaluation; this campaign's test set cannot become a new tuning target while retaining its original validation claim.

Raw audio, references, weights, features and trained artifacts remain local. Model, runtime, corpus and redistribution terms stay separate in the [license audit](models/license-audit.md). Upstream foundation-model pretraining membership is unaudited. The [audit index](audits/README.md) retains actual failures, prospective repairs, provenance checks and publication limits.
