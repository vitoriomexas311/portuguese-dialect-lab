"""Verify a genuine D38 refit against its previously saved fixed-vote diagnostic."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .aggregation_analysis import parse_predictions
from .benchmark import DataError
from .cohort_reporting import cohort_spec
from .io import revision,utcnow,write_json


def verify(run_path,diagnostic_path,output=None,tolerance=1e-5):
    run_blob=Path(run_path).read_bytes();diagnostic_blob=Path(diagnostic_path).read_bytes()
    run=json.loads(run_blob);diagnostic=json.loads(diagnostic_blob)
    if (run.get('method_id')!='D38' or run.get('feature')!='multi_encoder_qwen' or
        diagnostic.get('status')!='completed_diagnostic' or diagnostic.get('diagnostic_id')!='fixed_four_encoder_equal_vote'):
        raise DataError('Explicit real D38 dev refit and declared fixed-vote diagnostic required')
    if not np.isfinite(tolerance) or not 0<tolerance<=1e-5:raise ValueError('Probability tolerance may not exceed1e-5')
    spec=cohort_spec(run)
    if spec is None or spec!=diagnostic.get('cohort'):raise DataError('Refit/diagnostic cohort fields differ')
    ids,speakers,y,p=parse_predictions(run)
    rows=diagnostic.get('predictions',[])
    lookup={row['id_hash']:row for row in rows}
    if len(lookup)!=len(rows) or set(lookup)!=set(ids):raise DataError('Refit/diagnostic anonymous clip sets differ')
    for i,cid in enumerate(ids):
        expected=lookup[cid]
        if expected['speaker_hash']!=speakers[i] or expected['reference']!=run['labels'][int(y[i])]:
            raise DataError('Refit/diagnostic group/reference pairing differs')
    q=np.asarray([lookup[cid]['probabilities'] for cid in ids],dtype=float)
    if q.shape!=p.shape or not np.isfinite(q).all() or (q<0).any() or not np.allclose(q.sum(1),1):
        raise DataError('Invalid diagnostic probability matrix')
    maximum=float(np.max(np.abs(p-q)));mean=float(np.mean(np.abs(p-q)))
    mismatches=int(np.sum(p.argmax(1)!=q.argmax(1)))
    expected_f1=diagnostic['closed_set_metrics']['fixed_four_encoder']['speaker_balanced_macro_f1']
    actual_f1=run['metrics']['speaker_balanced_macro_f1']
    passed=maximum<=tolerance and mismatches==0 and bool(np.isclose(actual_f1,expected_f1,atol=1e-9,rtol=0))
    result=dict(status='refit_verified' if passed else 'refit_mismatch',generated_at=utcnow(),verification_code_commit=revision(),
        verification_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        run_id=run['run_id'],run_sha256=hashlib.sha256(run_blob).hexdigest(),diagnostic_sha256=hashlib.sha256(diagnostic_blob).hexdigest(),
        cohort=spec,clips=len(ids),groups=len(set(speakers)),probability_tolerance=tolerance,
        maximum_absolute_probability_difference=maximum,mean_absolute_probability_difference=mean,
        argmax_mismatches=mismatches,actual_macro_f1=actual_f1,diagnostic_macro_f1=expected_f1,
        scope='Actual fitted classifier predictions versus prior declared fixed vote on identical saved development units; no models/audio/test access or independent quality claim')
    if output is not None:write_json(output,result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True);parser.add_argument('--diagnostic',required=True);parser.add_argument('--output',required=True)
    args=vars(parser.parse_args());args['run_path']=args.pop('run');args['diagnostic_path']=args.pop('diagnostic')
    result=verify(**args);print(json.dumps(result,indent=2))
    if result['status']!='refit_verified':raise SystemExit(2)


if __name__=='__main__':main()
