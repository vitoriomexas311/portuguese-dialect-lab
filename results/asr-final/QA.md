# Actual ASR final-render QA

All four actual figures were reviewed at full resolution: the two DEV route diagnostics and two held-out selected-policy panels. Labels, long region names, heatmap values/contrast, legends, axis directions and source-support counts are readable. The national paired interval lies on the worse-than-generic side; the generic regional identity comparison remains exactly zero.

The installed root `.venv` imported root source with PYTHONPATH/PYTHONHOME absent. The command supplied routing and held-out report flags only, with no `--asr-plans` or `--paired`. No private prediction, audio, model or source manifest was opened, and no generic bootstrap/model evaluation was repeated.

All 42 aggregate CSV rows joined uniquely to saved metadata on cohort/method/label, with exact report path/SHA and numeric agreement. Both paired CSV rows equal the existing 1000-resample/seed42 saved intervals. The first rendering attempt succeeded; there are no hidden early schema failures.

The national frozen route worsened held-out WER from 0.05420 to 0.08463 (stored difference +0.03043, interval [0.00487, 0.06432]); pt-BR route/generic WER is 0.12871/0.06785 and pt-PT is 0.04055/0.04055. Selection is unchanged. The five-region generic winner has identical reused selected/global WER 0.11991 on 98 clips/13 source accounts, which is not a routing improvement.

DEV and held-out populations remain separate. Oracle/wrong controls are nondeployable reference diagnostics. “1000-speaker” in the plot is shorthand for 1000 bootstrap resamples of the 18 or 13 source-account groups; it does not assert 1000 distinct people. Account identity and upstream foundation pretraining membership are unaudited. English quality is outside this report.

Machine-readable input/source/image hashes, dimensions, joins and exact values: [QA JSON](../infrastructure/asr-final-render-qa.json).
