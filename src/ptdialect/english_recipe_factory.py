"""Metadata-only factories for the three predeclared NATIONAL English mechanisms."""
from __future__ import annotations

import argparse
from pathlib import Path

from . import asr_conditioning_controller as controller, english_batch_runtime as batch
from . import policy_evaluation as conditional, selected_asr_policy_runtime as speech
from .downstream import TRANSLATION_MODELS
from .io import read_committed_json,revision,utcnow,write_json
from .native_quality_queue import OPUS_REVISION,sha

NAMES=('opus','mlx','direct')


def national_plan(path):
    plan=controller.validate_plan(path)
    if (plan['cohort']['evaluation_digest']!=conditional.NATIONAL_DEV_DIGEST
            or plan['wrong_label_order']!=['pt-BR','pt-PT']):
        raise ValueError('English factories require the actual predeclared NATIONAL BR/PT ASR plan')
    return plan


def mechanisms(plan):
    from .mlx_mt import MLXTranslationAdapter
    from .selected_runtime import MT_MODEL,mt_pins
    adapter=MLXTranslationAdapter()  # Constructor checks metadata/assets; no neural load.
    try:pin=mt_pins(adapter.identity)
    finally:adapter.close()
    direct=dict(plan['runtime'][plan['prompt_model']]['candidate'],task='translate')
    return dict(opus=dict(type='text_mt',name='opusmt',model_id=TRANSLATION_MODELS['opusmt'],revision=OPUS_REVISION),
                mlx=dict(type='mlx_text_mt',model_id=MT_MODEL,pins=pin),
                direct=dict(type='direct_speech',candidate=direct))


def prepare_specs(plan_file,output_directory):
    output=Path(output_directory)
    if output.exists():raise FileExistsError('Use a new versioned English spec directory')
    plan=national_plan(plan_file);protocol=read_committed_json(conditional.ENGLISH_PROTOCOL)
    if protocol.get('schema')!='english-comparison-protocol-v1':raise ValueError('Committed three-method English protocol required')
    values=mechanisms(plan)
    snapshots={key:batch.english_snapshot(value) for key,value in values.items()}
    output.mkdir(parents=True)
    files={}
    for name in NAMES:
        path=output/(name+'.json');write_json(path,values[name]);files[name]=conditional.binding(path)
    result=dict(schema='national-english-spec-preparation-v1',created_at=utcnow(),code_commit=revision(),
        source_sha256=sha(__file__),asr_plan=conditional.binding(plan_file),english_protocol=conditional.binding(conditional.ENGLISH_PROTOCOL),
        mechanism_files=files,english_snapshots=snapshots,neural_model_loaded=False,audio_read=False,
        choice='best NATIONAL generic ASR Whisper chosen before English quality; three mechanisms are fixed')
    write_json(output/'preparation.json',result);return result


def prepare_recipes(plan_file,policy_file,spec_directory,output_directory):
    output=Path(output_directory)
    if output.exists():raise FileExistsError('Use a new versioned English recipe directory')
    plan=national_plan(plan_file);audit=read_committed_json(Path(spec_directory)/'preparation.json')
    if (audit.get('schema')!='national-english-spec-preparation-v1' or audit.get('source_sha256')!=sha(__file__)
            or audit.get('asr_plan')!=conditional.binding(plan_file)):
        raise ValueError('Commit unchanged actual NATIONAL spec preparation before recipes')
    conditional.read_bound(audit['english_protocol'])
    specs={key:conditional.read_bound(audit['mechanism_files'][key]) for key in NAMES}
    if specs!=mechanisms(plan):raise ValueError('Actual pinned English mechanisms changed since preparation')
    if {key:batch.english_snapshot(value) for key,value in specs.items()}!=audit['english_snapshots']:
        raise ValueError('English assets/runtime changed since source-bound preparation')
    context=speech.resolve(policy_file)
    if context['policy']['plan']!=conditional.binding(plan_file):raise ValueError('National ASR policy uses a different matched DEV plan')
    kind=context['policy']['selected_policy'];output.mkdir(parents=True);files={}
    for name in NAMES:
        path=output/(name+'.json')
        if kind=='generic':
            recipe=batch.canonical_recipe(dict(global_asr=plan['runtime'][plan['global_model']]['candidate'],
                english=specs[name],prompt=None,dialect_conditioning={'validated':False}))
            write_json(path,recipe)
        else:conditional.prepare_english_recipe(policy_file,audit['mechanism_files'][name]['path'],path)
        files[name]=conditional.binding(path)
    result=dict(schema='national-english-recipe-preparation-v1',created_at=utcnow(),code_commit=revision(),
        source_sha256=sha(__file__),asr_plan=conditional.binding(plan_file),asr_policy=conditional.binding(policy_file),
        committed_specs=conditional.binding(Path(spec_directory)/'preparation.json'),recipe_files=files,
        selected_asr_policy=kind,runner='ptdialect.sealed_english' if kind=='generic' else 'ptdialect.policy_evaluation',
        model_run=False,selection_created=False,sealed_test_accessed=False)
    write_json(output/'preparation.json',result);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('specs');p.add_argument('plan_file');p.add_argument('output_directory')
    p=sub.add_parser('recipes');p.add_argument('plan_file');p.add_argument('policy_file');p.add_argument('spec_directory');p.add_argument('output_directory')
    args=vars(parser.parse_args());action=args.pop('action')
    value=prepare_specs(**args) if action=='specs' else prepare_recipes(**args)
    print({'schema':value['schema'],'model_run':False,'selection_created':False})


if __name__=='__main__':main()
