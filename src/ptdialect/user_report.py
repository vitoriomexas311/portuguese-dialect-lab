"""Assemble a curated research hub; final outcomes require an explicit opt-in."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import shlex
from pathlib import Path
import subprocess

from .io import read_committed_json,revision,utcnow,write_json

SAFE_INPUTS={'inventory':'results/checkpoints/research-evidence-inventory.json',
             'coverage':'results/coverage/coverage-source-table.json',
             'development':'results/development-growth/source-tables.json'}
SLOTS=('detector','external','asr','english')
STATES={'pending','partial','completed','blocked','failed'}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relative_path(path):
    p=Path(path)
    if p.is_absolute() or '..' in p.parts or not p.parts or p.parts[0] not in {'docs','results','configs'}:
        raise ValueError('Report inputs must be repository-relative docs/results/configs paths')
    if Path.cwd().resolve() not in p.resolve().parents or p.is_symlink():
        raise ValueError('Report inputs must resolve within this repository and not be symlinks')
    return p.as_posix()


def tracked(path):
    path=relative_path(path)
    if subprocess.run(['git','ls-files','--error-unmatch','--',path],capture_output=True).returncode:
        raise ValueError('Report link/input must be tracked: '+path)
    return path


def validate_inventory(value):
    ids=value['completed_method_ids']
    if len(ids)!=len(set(ids)) or set(ids)!={f'D{i:02d}' for i in range(1,39)}:
        raise ValueError('Configuration census must explicitly identify D01–D38 without duplicates')
    if value['primary_configurations_completed']!=30 or value['supplemental_configurations_completed']!=8:
        raise ValueError('Primary/supplemental census inconsistent')
    if sum(value['experiment_status_counts'].values())!=value['experiment_records']:
        raise ValueError('Experiment record statuses do not sum to snapshot count')
    if sum(value['active_learning_status_counts'].values())!=value['active_learning_records']:
        raise ValueError('Active-learning record statuses do not sum to snapshot count')
    return True


def validate_coverage(value):
    counts=value['status_counts'];items=value['inventory']
    if len(items)!=30 or len({r['target_id'] for r in items})!=30 or sum(counts.values())!=30:
        raise ValueError('Coverage inventory must retain all 30 unique targets')
    if counts!={status:sum(r['status']==status for r in items) for status in ('supported','exploratory','unsupported')}:
        raise ValueError('Coverage status counts inconsistent')
    if any(r.get('primary_supported')!=(r['status']=='supported') for r in items):
        raise ValueError('Coverage status differs from exact-target support')
    return True


def outcome_slots(value=None):
    slots={name:{'status':'pending','summary':'Final aggregate evidence has not yet been included in this snapshot.'} for name in SLOTS}
    if value is None:return slots
    if value.get('schema')!='approved-final-report-sections-v1' or not value.get('approval_context'):
        raise ValueError('Expected a coordinator-curated final-report manifest with approval context')
    if set(value.get('sections',{}))-set(SLOTS):raise ValueError('Unrecognized downstream section')
    for name,row in value['sections'].items():
        if row.get('status') not in STATES or not row.get('summary'):raise ValueError('Outcome section needs explicit status and summary')
        if row['status']!='pending':
            required=('markdown_path','markdown_sha256','evidence_json','evidence_sha256','evidence_schema')
            if any(not row.get(key) for key in required):raise ValueError('Nonpending outcomes require pinned aggregate Markdown/JSON evidence')
            for key in ('markdown_path','evidence_json'):
                p=relative_path(row[key])
                if p.startswith('results/experiments/') or '/.artifacts/' in p or Path(p).suffix not in {'.md','.json'}:
                    raise ValueError('Final assembler accepts aggregate reports, not raw experiments/audio/artifacts')
        slots[name]=dict(row)
    return slots


def generate(config='configs/user-report.json',output='results/FINAL_REPORT.md',outcomes=None,include_final_outcomes=False):
    if outcomes and not include_final_outcomes:raise ValueError('Final outcome inputs require --include-final-outcomes after coordinator authorization')
    if include_final_outcomes and not outcomes:raise ValueError('Explicit committed outcome manifest required')
    sources={}
    def read(path):
        tracked(path);value=read_committed_json(path);sources[path]={'sha256':sha(path),'schema':value.get('schema','aggregate-without-schema')};return value
    catalog=read(config);values={key:read(path) for key,path in SAFE_INPUTS.items()}
    validate_inventory(values['inventory']);validate_coverage(values['coverage'])
    if values['development'].get('test_records_read') or values['development'].get('audio_or_artifacts_read'):
        raise ValueError('Development source must be DEV-only aggregate')
    slots=outcome_slots(read(outcomes) if outcomes else None)
    for name,row in slots.items():
        if row['status']=='pending':continue
        for key,checksum in [('markdown_path','markdown_sha256'),('evidence_json','evidence_sha256')]:
            tracked(row[key])
            committed=subprocess.check_output(['git','show',f"HEAD:{row[key]}"],stderr=subprocess.DEVNULL)
            if committed!=Path(row[key]).read_bytes() or sha(row[key])!=row[checksum]:
                raise ValueError('Approved aggregate report checksum/committed bytes differ: '+name)
        actual=read(row['evidence_json'])
        if actual.get('schema')!=row['evidence_schema']:raise ValueError('Approved report schema differs: '+name)
        sources[row['markdown_path']]={'sha256':row['markdown_sha256'],'role':'coordinator-approved aggregate narrative'}
    navigation=[]
    for section in catalog['reading_paths']:
        for row in section['links']:navigation.append({'section':section['title'],'label':row['label'],'path':tracked(row['path'])})
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    link=lambda label,path:f'[{label}]({os.path.relpath(path,output.parent)})'
    inventory=values['inventory'];coverage=values['coverage'];dev=values['development']
    lines=['# Portuguese Dialect Lab: research handoff','',
        'Portuguese dialect detection comes first, followed by Portuguese transcription and English translation. The repository contains an audited thirty-target research inventory and measured detector/active-learning experiments. It does not establish recognition of every Portuguese dialect.','',
        f"Exact-target data coverage remains **{coverage['status_counts']['supported']} primary-supported, {coverage['status_counts']['exploratory']} exploratory and {coverage['status_counts']['unsupported']} unsupported**. Country identification, broad regional categories and fine regional targets are separate tasks. Unknown or unacquired speakers are not measured zeros.",'',
        '## Final evaluation status','',
        'Final results below come from committed aggregate evidence. A successful download, resource gate, implementation control or DEV selection does not complete a final quality evaluation.','',
        '| Evaluation | Included status | Evidence |','|---|---|---|']
    names={'detector':'Frozen detector tests','external':'Reserved VoxForge external challenge','asr':'Portuguese ASR and dialect conditioning','english':'English translation with independent references'}
    for name,row in slots.items():
        evidence=link('aggregate report',row['markdown_path']) if row.get('markdown_path') and row['status']!='pending' else 'Not included'
        lines.append(f"| {names[name]} | {row['status']} | {evidence} |")
    for name,row in slots.items():lines+=['',f"**{names[name]}:** {row['summary']}"]
    lines+=['','These statuses describe evidence included here, not live process state. No missing result is zero accuracy, and no final winner is selected from test results.','',
        '## What actually completed: units and dated counts','',
        f"The committed {link('record inventory',SAFE_INPUTS['inventory'])} was assembled from source commit `{inventory['source_commit']}`. Its counts are a dated snapshot, not an automatic census of current or running jobs.",'',
        f"- **{inventory['primary_configurations_completed']} primary configurations D01–D30 and {inventory['supplemental_configurations_completed']} supplemental configurations D31–D38** have completed evidence on their declared tasks. These are configurations across shared method families, not 38 independent foundation models or 38 complete thirty-dialect systems.",
        f"- **{inventory['active_learning_records']} active-learning records**, with statuses `{json.dumps(inventory['active_learning_status_counts'],sort_keys=True)}`, represent four separate 18-run studies (two representations/detectors × two cohorts × six strategies × three seeds). They are simulated label reveals, not 72 new detector methods or live human annotation.",
        f"- **{inventory['experiment_records']} experiment records** have snapshot statuses `{json.dumps(inventory['experiment_status_counts'],sort_keys=True)}`. Repeated seeds, budgets, checkpoints, smoke results, provenance-invalid attempts and shared test populations do not create independent methods/replications.",
        f"- The separate matched label-budget/data-extension report contains **{dev['actual_DEV_results']} actual DEV runs** (18 budget comparisons plus 3 training-append runs). These do not add method IDs.",'',
        'Historical failures remain visible even after a configuration later succeeds. Blocked data and unvalidated source alignment are distinct from failed model quality. Use the linked detector aggregate for exact completed, missing, failed and unavailable test-cell counts.','',
        '## Data scope and worldwide gaps','',
        link('Worldwide coverage figures and source tables','results/coverage/README.md')+' distinguish the exact-target inventory from four related benchmark tasks. No broad parent label proves its city/region descendants, and overlapping CV17/CV22 contributor pools must not be added.','',
        '!['+'Thirty-target data inventory'+']('+os.path.relpath('results/coverage/worldwide-inventory.png',output.parent)+')','',
        'The primary eligibility rule remains at least 20 supplied independent-group proxies per label, five development and five test groups, ten usable capped minutes and verified provenance/rights. Contributor accounts are not verified unique people. The five-label fine task is exploratory and has only 13 DEV accounts; a high national-variety score cannot repair that evidence gap.','',
        'All eight African/Asian overseas targets remain unsupported by a qualifying acquired benchmark. Published interviews, media entries and text profiles are not interchangeable with usable, licensed, independently grouped speech. Portuguese-based creoles and generic learner accents cannot fill missing Portuguese community labels. The CORDIAL pilot produced only two unvalidated candidate spans and no central-southern candidates; it creates no primary dialect dataset.','',
        '## Retained negative and diagnostic evidence','',
        '- LoRA adaptation lowered matched fine-region DEV quality under the bounded tested recipe; this does not establish that all fine-tuning fails.',
        '- Regional active-learning gains were absent or small and unstable across the declared studies. Binary entropy/margin rankings can coincide; they are not independent confirmations.',
        '- Withheld-category diagnostics show that confident closed-set decisions can accept an unseen regional category. Distance scores did not establish universal unknown-dialect rejection.',
        '- More labels did not consistently improve DEV scores. The small TRAIN append improved all three matched 1.0-label controls yet did not beat the retained original 0.8 fine recipe. Changed fullDEV populations must not be compared causally with capped screening scores.',
        '- Source, lexical, speaker, recording-channel and read-speech effects remain plausible. Reference-text controls are oracle diagnostics and are not deployable detectors. Corpus licenses and model-weight licenses remain separate.','',
        '## Reading paths','']
    for section in catalog['reading_paths']:
        lines += [f"### {section['title']}",'',section['purpose'],'']
        lines += ['- '+link(row['label'],row['path']) for row in section['links']]
        lines.append('')
    lines += ['## Reproducibility and report boundaries','',
        'Every scored experiment retains its source/configuration, data identity and status. Models, source audio, restricted transcripts, reference translations and feature arrays stay outside Git. Source and weight rights are audited separately; research-restricted corpus permission does not become a permissive deployment license.','',
        'This assembler reads only three whitelisted committed aggregate JSON inputs, its navigation config and optional explicitly approved aggregate outcome reports. It never scans raw experiment JSONs, opens audio/model artifacts, scores examples, refits/calibrates, reranks candidates or updates selection freezes. Local link validation checks tracked paths without loading linked research contents.','',
        'Regenerate this report from its committed inputs:','',
        '```sh','.venv/bin/python -m ptdialect.user_report' +
        (' --include-final-outcomes --outcomes '+shlex.quote(str(outcomes)) if outcomes else ''),'```','',
        'Final outcome inclusion requires a committed coordinator-curated section manifest plus `--include-final-outcomes --outcomes PATH`; see '+link('assembler protocol','docs/reporting/USER_REPORT.md')+'. The opt-in is a workflow guard, not an assertion that a report is scientifically correct or that authorization exists independently of the coordinator.','']
    output.write_text('\n'.join(lines))
    record={'schema':'user-research-report-inventory-v1','created_at':utcnow(),'generator_commit':revision(),'generator_sha256':sha(__file__),
            'sources':sources,'navigation':navigation,'outcome_slots':slots,'included_final_outcomes':bool(outcomes),
            'raw_experiment_or_audio_or_artifact_reads':False,'selection_or_quality_recomputation':False,
            'inventory_asof_source_commit':inventory['source_commit'],'output_markdown':str(output),'output_sha256':sha(output)}
    write_json(output.with_suffix('.inventory.json'),record);return record


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',default='configs/user-report.json');p.add_argument('--output',default='results/FINAL_REPORT.md');p.add_argument('--outcomes');p.add_argument('--include-final-outcomes',action='store_true');a=p.parse_args()
    r=generate(a.config,a.output,a.outcomes,a.include_final_outcomes);print(json.dumps({'output':str(a.output),'final_outcomes_included':r['included_final_outcomes']}))
