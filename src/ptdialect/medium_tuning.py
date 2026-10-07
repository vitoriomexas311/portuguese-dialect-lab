"""Training-only medium C selection followed by one matched outer-dev measurement."""
from contextlib import ExitStack, nullcontext
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
from .io import revision, utcnow, write_json
from .stage_medium import MODEL_ID, PIN


def main():
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    from . import features, mlx_features
    from .ecapa_study import cohort_rows
    from .model_variants import scoped_feature_models, helper_sha256
    from .runner import experiment
    from .tuning import run_tuning, C_GRID
    screening = json.loads(Path('results/infrastructure/whisper-medium-screening.json').read_text())
    if screening['status'] != 'completed':
        raise ValueError('Both larger-encoder development screens must finish first')
    baselines={}
    for mode in ('fine','national'):
        _,_,_,_,expected=cohort_rows(mode)
        matches=[]
        for path in sorted(Path('results/experiments/D11').glob('*.json')):
            row=json.loads(path.read_text())
            if (row.get('status')=='completed' and row.get('evaluation_split')=='dev'
                    and row.get('feature_model_overrides')=={'whisper':MODEL_ID}
                    and row.get('estimator_parameters',{})=={}
                    and all(row.get(key)==value for key,value in expected.items())
                    and len(row.get('feature_identities',[]))==1
                    and row['feature_identities'][0].get('model_id')==MODEL_ID
                    and row['feature_identities'][0].get('revision')==PIN):matches.append(str(path))
        if not matches:
            raise ValueError('A complete unambiguous default-medium baseline is required: '+mode)
        baselines[mode]=matches[-1]
    output = Path('results/tuning/medium-follow-up.json')
    if output.exists():
        raise FileExistsError('Preserve earlier follow-up evidence')
    report = dict(status='running', started_at=utcnow(), code_commit=revision(),
        wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        feature_model_overrides={'whisper': MODEL_ID}, feature_revisions={MODEL_ID: PIN},
        feature_override_helper_sha256=helper_sha256(), grid=list(C_GRID),
        unambiguous_default_baselines=baselines,
        policy='Three-fold TRAIN-group C selection; only the selected C gets one outer-DEV measurement; no tests',
        forbidden_calls={}, jobs=[])
    write_json(output, report)
    def deny(name):
        def call(*args, **kwargs):
            report['forbidden_calls'][name] = report['forbidden_calls'].get(name, 0) + 1
            raise RuntimeError('Medium follow-up is strictly cache-only: ' + name)
        return call
    with ExitStack() as guards, scoped_feature_models({'whisper': MODEL_ID}, 10):
        features.MODEL_REVISIONS[MODEL_ID] = PIN
        guards.enter_context(patch.object(features, '_FrozenEncoder', side_effect=deny('encoder')))
        guards.enter_context(patch.object(features, '_audio', side_effect=deny('audio')))
        guards.enter_context(patch.object(mlx_features, '_execute', side_effect=deny('mlx_worker')))
        # Read-only cached rows need no exclusive model lease. Missing rows still
        # fail under the three guards above; no extractor/source identity changes.
        guards.enter_context(patch.object(features, '_model_lock', side_effect=lambda *a, **k: nullcontext()))
        for mode in ('fine', 'national'):
            manifest, _, _, _, _ = cohort_rows(mode)
            tuned, path = run_tuning(manifest, 'D11', output=f'results/tuning/medium-{mode}.json')
            job = dict(mode=mode, tuning_evidence=str(path), tuning_status=tuned['status'])
            report['jobs'].append(job)
            write_json(output, report)
            if tuned['status'] != 'completed':
                report.update(status='failed', finished_at=utcnow())
                write_json(output, report)
                raise SystemExit(2)
            measured, path = experiment(manifest, 'D11', whisper_model=MODEL_ID,
                regularization=tuned['selected_C'], allow_exploratory=mode == 'fine')
            job.update(selected_C=tuned['selected_C'], development_evidence=str(path),
                development_status=measured['status'])
            write_json(output, report)
            if measured['status'] != 'completed':
                report.update(status='failed', finished_at=utcnow())
                write_json(output, report)
                raise SystemExit(2)
    report.update(status='completed', finished_at=utcnow())
    write_json(output, report)


if __name__ == '__main__':
    main()
