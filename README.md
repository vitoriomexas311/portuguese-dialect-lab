# Portuguese Dialect Lab

Private, local-compute research into **Portuguese dialect detection first**, Portuguese transcription second, and English translation third.

The active campaign is on [`codex/research-001`](https://github.com/vitoriomexas311/portuguese-dialect-lab/tree/codex/research-001). Results are evidence, not a claim of universal dialect coverage. The goal is 30 detector configurations across distinct method families, an audited worldwide target inventory, simulated active learning, and reproducible downstream comparisons within approximately 12 hours.

No paid services or cloud GPUs. Raw audio and model downloads stay outside Git. Data, model, and code licenses are tracked separately.

Start with the [live research report](results/REPORT.md), [methodology and literature](docs/methods/README.md), [worldwide target inventory](docs/taxonomy/INVENTORY.md), and [reproduction commands](docs/REPRODUCE.md).

Use the [matched cohort reports](results/COHORTS.md) for fair model comparisons,
and the [worldwide coverage figures](results/coverage/README.md) for what the
data actually supports. Country labels, broad regional self-reports and local
speech-community targets remain different tasks.

The [unseen-category diagnostic](results/open-set/README.md) found that high
closed-set confidence often accepts a withheld regional category. Thresholding
does not establish recognition of unrepresented dialects. The inference output
therefore lists its trained labels and this scope explicitly.

Research includes the [actual LoRA adaptation result](results/experiments/D35/README.md),
[negative regional active-learning result](results/active/70f80f1e17e5-whisper/REPORT.md),
[overseas source audit](docs/data/OVERSEAS_COVERAGE.md), and
[machine-hypothesis generation protocol](docs/downstream/hypothesis-screening.md).
All outcomes are retained. A staged model, successful resource gate or passing
implementation test is distinct from measured dialect or transcription quality.

The first primary benchmark evaluates **Brazilian versus European Portuguese**, with 87 supplied contributor groups. A separate five-region Brazilian benchmark uses 62 contributor groups and is explicitly exploratory. Neither benchmark establishes detection of 30 regional dialects. Audio is volunteered read speech; labels are corpus self-reports, not independent expert judgments.

Synthetic checks validate implementation only. Completed, failed, blocked, and unrun experiments remain separate. Validation scores select recipes; test evaluation requires a recorded selection freeze. The campaign also investigates speaker/source bias, simulated speaker-group active learning, calibrated abstention, and whether dialect conditioning actually improves ASR.

Upstream foundation-model pretraining membership is **unaudited**. Local
speaker/session/hash isolation controls our own classifier/adaptation splits;
it does not prove benchmark speech was absent from pretrained encoders, ASR
or translation models. See the [reproduction scope](docs/REPRODUCE.md#upstream-pretraining-membership).
