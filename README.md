# Portuguese Dialect Lab

Research into **Portuguese dialect detection first**, Portuguese transcription second and English translation third. This repository tracks actual experiments, reproducible code, literature, data rights and failures on local hardware.

The worldwide inventory has 30 operational research targets. **It does not establish detection of all 30 dialects:** no exact regional inventory target currently meets the primary data gate. Four have exploratory data; 26 remain unsupported. The national pt-BR/pt-PT benchmark and broad regional categories are separate tasks. Audio is volunteered read speech, with corpus self-report labels and contributor accounts rather than independently adjudicated dialects and verified unique people.

Start with the [research handoff and results](results/FINAL_REPORT.md). Frozen detector, external-source, Portuguese ASR and English evaluations are complete. The chosen country detector scored test macro-F1 0.898 and external macro-F1 0.930; the external Portugal-labeled side has only two accounts. Country routing worsened held-out account/label-macro normalized word error to 8.46%, versus 5.42% for global Whisper large-v3; the fine-region generic Parakeet policy scored 11.99%. The DEV-selected OPUS English cascade scored chrF++ 69.43 and BLEU 50.38 on 100 human-reference test clips; direct Whisper scored 71.33/52.95, with an inconclusive paired chrF++ difference.

| Read next | What it answers |
|---|---|
| [Selected detector test results](results/selected-detectors/README.md) | How well do the fixed country and regional models generalize, and when do they abstain? |
| [All frozen detector figures](results/final-detectors/INDEX.md) | Compare the fixed methods by task, audio cap and label budget. |
| [Reserved external source test](results/external-final.v2/README.md) | Inspect whole-cohort transfer, all three matched-budget finalists and the two-account PT limitation. |
| [Actual held-out ASR and routing](results/asr-final/README.md) | Did dialect prompting/routing improve transcription after development selection? |
| [Five generic ASR candidates](results/asr-development/README.md) | Compare actual development transcription quality on both cohorts. |
| [Actual English comparison](results/english-final/README.md) | Compare three fixed methods on 50 DEV and 100 human-reference test clips. |
| [Checked experimental pipeline](docs/downstream/composite-pipeline.md) | Run the exact chosen detector/ASR/English policy and inspect its limits. |
| [Continuous 65-second execution](results/functional-pipeline/README.md) | Verify complete chunk coverage and actual runtimes without claiming accuracy. |
| [World coverage and source matrices](results/coverage/README.md) | Which communities have usable data, and which remain unknown or unacquired? |
| [D01–D38 methods and primary literature](docs/methods/README.md) | What differs among 30 primary and 8 supplemental configurations? |
| [Matched development cohorts](results/COHORTS.md) | Which scores can be compared on identical populations? |
| [Active-learning evidence](results/active/d27-summary/README.md) | Do retrospective acquisition policies improve real learning curves? |
| [Label budgets and TRAIN-only growth](results/development-growth/README.md) | Did more supplied labels or extra accounts help matched DEV recipes? |
| [Negative LoRA result](results/experiments/D35/README.md) | What happened when the bounded encoder adapter was actually trained? |
| [Confidence and contributor errors](results/calibration-errors/README.md) | How reliable are fixed-winner confidence scores and where do errors concentrate? |
| [Unseen-category diagnostic](results/open-set/README.md) | Why is closed-set confidence insufficient for unseen dialect coverage? |
| [Overseas source audit](docs/data/OVERSEAS_COVERAGE.md) | What blocks African/Asian Portuguese benchmark acquisition? |
| [Reproduction and environment](docs/REPRODUCE.md) | How are code, data, model identities, tests and failures reproduced? |

The bounded campaign is on [`codex/research-001`](https://github.com/vitoriomexas311/portuguese-dialect-lab/tree/codex/research-001), under the [protocol allowing up to 12 hours](docs/CAMPAIGN.md). Repeated seeds, training budgets, shared test data and 72 simulated acquisition runs do not become independent methods or new human annotations. All outcomes are retained; no worldwide optimum is claimed.

Upstream foundation-model pretraining membership is **unaudited**. Local
speaker/session/hash isolation controls our own classifier/adaptation splits;
it does not prove benchmark speech was absent from pretrained encoders, ASR
or translation models. See the [reproduction scope](docs/REPRODUCE.md#upstream-pretraining-membership).

The campaign measured 30 primary and eight supplemental detector configurations, completed 72 simulated acquisition runs, and passed the same 427 implementation checks in both working and fresh offline environments. Read the [closeout](docs/CAMPAIGN_CLOSEOUT.md) and [separate completion/failure ledger](results/completion-ledger/README.md).

Raw audio, models, features and restricted references stay outside Git. Data, model-weight, code and redistribution rights are tracked separately. No paid compute or production app services are part of this research.

Git commit dates were intentionally reassigned to October 1–14, 2026 at the owner’s request. Actual research timestamps remain in the records. See the [commit-date provenance and mapping](docs/reporting/COMMIT_DATE_ADJUSTMENT.md).
