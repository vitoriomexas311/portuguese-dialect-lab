# Reproduce the local research

Use the active `codex/research-001` branch. The observed environment is macOS ARM64 with Python 3.11.18, Apple M1, 16 GB RAM. Exact core packages are in `requirements.lock.txt`; separate operating systems may need different binary wheels. Torch uses CPU because the installed Torch/MPS combination crashed natively. The separately pinned native and MLX runtimes have their own actual Metal evidence. No paid services are required.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -m unittest discover -s tests -v
```

Tests check scientific invariants and interface behavior, not dialect accuracy. Model downloads are public, pinned at the actual experiment's recorded revision. Do not count infrastructure smoke results as task performance.

At commit `f433bd4`, a detached clean checkout and newly created core environment
installed all 65 locked distributions plus the editable project from the local
wheel cache, with no network or model downloads. All **208 controls passed**.
The [recorded reproduction evidence](../results/infrastructure/clean-core-reproduction-f433bd4.json)
distinguishes that same-machine check from an external-machine or corpus
redownload reproduction. Later commits require their own focused verification.

Optional runtimes are separate. ECAPA uses `requirements-ecapa.txt` with the
[original-package constraints and offline model gate](methods/ecapa-run-protocol.md).
The Qwen encoder/ASR environment uses `requirements-mlx-asr.lock.txt`; do not add
packages to it after feature identities are recorded. The instruction-model MT
candidate has a [separate environment audit and runtime recipe](downstream/mlx-mt-runtime.md).
Native [Whisper](downstream/whisper-cpp.md) and
[Parakeet](downstream/parakeet-native.md) binaries, dependent libraries, source
revisions and weight hashes are validated independently of Python wheels.

## Acquire and prepare

Read [the historical Common Voice basis](data/COMMON_VOICE_HISTORICAL_BASIS.md) and [source audit](data/SOURCE_AUDIT.md) first. Keep raw audio and reference text local. Full acquisition command options are discoverable with:

```sh
.venv/bin/python -m ptdialect.data --help
```

Once the audited canonical raw manifest exists:

```sh
.venv/bin/ptdialect prepare .artifacts/data/common_voice_17_0/manifest.raw.jsonl --labels pt-BR pt-PT
.venv/bin/ptdialect validate .artifacts/data/benchmark.jsonl
.venv/bin/ptdialect prepare .artifacts/data/common_voice_17_0/manifest.regional.raw.jsonl --output .artifacts/data/benchmark-regional.jsonl --evidence results/data/benchmark-regional.json --max-per-label 200
```

The exact clip IDs, text, paths and speech stay in local manifests. Public Git evidence contains aggregate counts, anonymous prediction hashes, model/config identities and manifest digests. A moved workspace changes absolute manifest paths and its full digest; content/split identity must additionally be compared before interpreting that change as a different benchmark.

## Screen detectors

```sh
PTDIALECT_DEVICE=cpu OMP_NUM_THREADS=4 .venv/bin/ptdialect experiment .artifacts/data/benchmark.jsonl D02
PTDIALECT_DEVICE=cpu OMP_NUM_THREADS=4 .venv/bin/python -m ptdialect.campaign .artifacts/data/benchmark.jsonl --methods D01 D02 D03 D04
.venv/bin/ptdialect report
```

Every experiment has a saved JSON configuration/result, exact code commit and local trained-model artifact. Machine-transcript and phone methods require genuine inference hypotheses first; reference text is deliberately removed from feature inputs. Context-requiring methods block when sources or hierarchy are absent. Retain those failures rather than silently substituting an easier method.

Use `--allow-exploratory` only for the separately identified regional benchmark. It does not change primary eligibility. The screening default uses 150 training clips and up to 50 validation clips per class, with identical speaker-round-robin sampling and seed 42. Eighty percent of sampled training speakers are labeled; remaining training speakers form an explicitly hidden-label pool. All methods share that design.

## Active learning, final selection and downstream work

```sh
.venv/bin/ptdialect active .artifacts/data/benchmark.jsonl --feature xlsr_mean
.venv/bin/ptdialect freeze .artifacts/data/benchmark.jsonl
.venv/bin/ptdialect experiment .artifacts/data/benchmark.jsonl D02 --split test --train-limit 10000 --eval-limit 10000 --bootstrap 1000
.venv/bin/python -m ptdialect.downstream --help
```

The test example succeeds only if D02 is actually in the recorded selection. Do not change a freeze after viewing test scores. The winner is selected on validation; report all frozen finalist test results without reselecting from them. Active learning queries entire supplied speaker groups and charges their retained audio; exact duration budgets differ slightly because groups are indivisible. Three matched seeds and six strategies are recorded.

Downstream ASR metrics require aligned Portuguese references. English accuracy requires verified human English references. If unavailable, translation remains qualitative and unmeasured. Confidence calibration is a development-set fit, not a guarantee of real-world certainty. A functioning pipeline is not evidence that dialect conditioning improves it.
