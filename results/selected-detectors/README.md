# Selected detector results

Country-variety recognition is measurable here. Reliable fine regional recognition remains unresolved; this research does not establish a 30-dialect detector.

The table copies the models and label budgets selected on development data before test access. These are canonical seed 42 results with audio capped at 10 seconds. Macro-F1 and coverage use equal total weight per supplied contributor account; accounts are grouping proxies, not independently verified unique people.

| Task | Frozen model | Test clips / accounts | Closed-set macro-F1 (95% interval) | Deployed macro-F1 | Coverage |
|---|---|---:|---:|---:|---:|
| Brazilian vs European Portuguese | D38 | 195 / 18 | 0.898 (0.781–0.978) | 0.894 | 98.83% |
| Five Brazilian regional self-reports | D27 | 99 / 13 | 0.464 (0.275–0.607) | 0.000 | 0.00% |
| Sao Paulo state vs South Brazil | D27 | 57 / 10 | 0.575 (0.286–0.835) | 0.000 | 0.00% |

Closed-set F1 forces a prediction among the known labels. Deployed scoring applies the stored development-selected threshold and counts abstentions as errors. Both regional policies reject every test clip: deployed F1 and coverage are zero, while accepted-only accuracy and risk are undefined. No threshold was changed after viewing test results.

D38 combines four independently fitted audio-representation heads (XLS-R, WavLM, Whisper-small and the Qwen audio tower); D27 uses the first three. Country-variety and broad regional categories do not establish fine speech-community coverage. Model-weight licenses differ; consult the [license audit](../../docs/models/license-audit.md).

| Task | 3 s cap F1 | 10 s cap F1 |
|---|---:|---:|
| Brazilian vs European Portuguese | 0.860 | 0.898 |
| Five Brazilian regional self-reports | 0.313 | 0.464 |
| Sao Paulo state vs South Brazil | 0.496 | 0.575 |

The complete frozen grid contains 96 completed test fits and 27 unavailable method/seed/30-second cells. Repeated budgets, seeds and data-choice views share test populations; these are not independent replications. Thirty-second accuracy is unmeasured because no natural test clip reaches 30 seconds. No padding or concatenation was used to fabricate a 30-second benchmark.

Saved intervals use 1,000 account bootstrap resamples stratified by reference label, conditional on the trained recipe. They do not correct adaptive development selection, annotation error or pretrained-model exposure. Foundation pretraining membership is unaudited. These short volunteered read-speech tests do not establish spontaneous-conversation, unseen-community or worldwide accuracy.

Inspect the [complete frozen test tables, intervals, seed stability and figures](../final-detectors/README.md), [confidence and account-error diagnostics](../calibration-errors/README.md), [worldwide support matrix](../coverage/README.md), and [matched development data-growth comparisons](../development-growth/README.md). The independent-source challenge and downstream ASR/English reports remain separate evidence.
