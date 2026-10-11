"""Find exactly the five accepted committed campaign DEV reports, without score selection."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re

from . import asr_conditioning_controller as controller
from .io import read_committed_json
from .native_quality_queue import COHORTS


def accepted_reports(cohort,native_campaign,qwen_campaign):
    if cohort not in COHORTS:raise ValueError('Use national or fine5 cohort')
    if any(not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,60}',value) for value in (native_campaign,qwen_campaign)):
        raise ValueError('Campaign IDs must be short lowercase identifiers')
    found={}
    for directory,kind in ((Path('results/native-campaign')/native_campaign,'native'),
                           (Path('results/qwen-asr-campaign')/qwen_campaign,'qwen')):
        for path in sorted(directory.glob('*.json')):
            event=read_committed_json(path)
            if event.get('status')!='completed' or 'asr_evidence' not in event:continue
            expected_stage=cohort+'-dev' if kind=='qwen' else None
            if kind=='qwen' and event.get('stage')!=expected_stage:continue
            if kind=='native' and event.get('stage') not in {cohort+'-'+model for model in ('small','medium','large-v3','parakeet')}:continue
            evidence=Path(event['asr_evidence'])
            if not evidence.resolve().is_relative_to((Path.cwd()/'results/asr').resolve()):
                raise ValueError('Accepted study must be local metadata under results/asr')
            report=read_committed_json(evidence);model=report.get('model')
            if (kind=='qwen' and model!='qwen3-asr-0.6b') or (kind=='native' and event['stage']!=cohort+'-'+str(model)):
                raise ValueError('Campaign stage/candidate identity differs from accepted report')
            if (report.get('status')!='completed' or report.get('split')!='dev' or report.get('condition')!='generic'
                    or report.get('task')!='transcribe' or report.get('translator') is not None):
                raise ValueError('Accepted campaign points to a non-generic/non-DEV study')
            if model in found:raise ValueError('Multiple accepted runs for one candidate; do not choose using scores')
            found[model]=evidence.as_posix()
    if set(found)!=set(controller.CANDIDATES):
        raise ValueError('All five accepted campaign candidates required; present: '+','.join(sorted(found)))
    return [found[model] for model in controller.CANDIDATES]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--cohort',choices=tuple(COHORTS),required=True)
    parser.add_argument('--native-campaign',required=True);parser.add_argument('--qwen-campaign',required=True)
    parser.add_argument('--prepare-plan');parser.add_argument('--native-plan',default='configs/native-asr-dev.v2.json')
    args=parser.parse_args();paths=accepted_reports(args.cohort,args.native_campaign,args.qwen_campaign)
    if args.prepare_plan:
        controller.prepare(COHORTS[args.cohort],paths,args.native_plan,args.prepare_plan,
            f'configs/native-prompts-{args.cohort}.v1.json')
    print(json.dumps(paths,indent=2))


if __name__=='__main__':main()
