import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ptdialect import qwen_asr_campaign as campaign
from ptdialect.asr_study import asr_metrics
from ptdialect.io import digest,write_json,write_jsonl


class QwenCampaignControls(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        original=Path.cwd();os.chdir(self.tmp.name);self.addCleanup(os.chdir,original)
        Path('config.json').write_text('{}')
        self.state_path=Path('.artifacts/qwen-asr-campaigns/fixture/state.json');self.state_path.parent.mkdir(parents=True)
        self.config={'assets':{'identity':{'checkpoint':'pinned'}}}

    def state(self,attempts):
        value={'campaign_id':'fixture','config_sha256':campaign.sha('config.json'),'attempts':attempts}
        write_json(self.state_path,value);return value

    def test_explicit_allocation_required_before_any_metadata_or_model_io(self):
        with patch.object(campaign,'committed_config') as gate:
            with self.assertRaisesRegex(ValueError,'allocation'):campaign.run('config.json','fixture')
            gate.assert_not_called()

    def test_resume_skips_completed_smoke_and_never_overwrites_earlier_attempts(self):
        self.state([dict(stage='smoke',status='completed',committed=True,files={}),
                    dict(stage='national-dev',status='completed',committed=True,files={})])
        stages=[]
        def execute(config,state,path,stage,tag):
            stages.append(stage);state['attempts'].append(dict(stage=stage,status='completed',committed=True,files={}))
            return {'status':'completed'}
        with patch.object(campaign,'committed_config',return_value=self.config),\
             patch.object(campaign.subprocess,'check_output',return_value='codex/fixture'),\
             patch.object(campaign,'execute',side_effect=execute):
            campaign.run('config.json','fixture',max_stages=3,allocated_model=True,allocation_tag='fixture')
        self.assertEqual(stages,['fine5-dev'])

    def test_failed_smoke_blocks_dev_unless_explicit_retry(self):
        self.state([dict(stage='smoke',status='failed',committed=True,files={})])
        with patch.object(campaign,'committed_config',return_value=self.config),\
             patch.object(campaign.subprocess,'check_output',return_value='codex/fixture'),patch.object(campaign,'execute') as execute:
            with self.assertRaisesRegex(ValueError,'explicit retry'):
                campaign.run('config.json','fixture',allocated_model=True,allocation_tag='fixture')
            execute.assert_not_called()

    def test_failed_evidence_commit_blocks_every_next_stage(self):
        self.state([dict(stage='smoke',status='completed',committed=False,files={})])
        with patch.object(campaign,'committed_config',return_value=self.config),\
             patch.object(campaign.subprocess,'check_output',return_value='codex/fixture'),\
             patch.object(campaign.journal,'ensure_commit',side_effect=ValueError('commit rejected')),\
             patch.object(campaign,'execute') as execute:
            with self.assertRaisesRegex(ValueError,'commit rejected'):
                campaign.run('config.json','fixture',allocated_model=True,allocation_tag='fixture')
            execute.assert_not_called()

    def test_live_interrupted_worker_blocks_recovery(self):
        write_json('checkpoint.json',{})
        self.state([dict(stage='smoke',status='running',watchdog_checkpoint='checkpoint.json')])
        with patch.object(campaign,'committed_config',return_value=self.config),\
             patch.object(campaign.watchdog,'live_recorded',return_value=[99]),\
             patch.object(campaign.journal,'ensure_commit') as commit:
            with self.assertRaisesRegex(ValueError,'still live'):campaign.recover('config.json','fixture')
            commit.assert_not_called()

    def fixture(self,stage='national-dev'):
        records=[dict(id='a',text='ola mundo',speaker_id='one',label='A'),
                 dict(id='b',text='bom dia',speaker_id='two',label='B')]
        rows=[dict(id=r['id'],prediction='' if i else r['text'],reference_pt=r['text'],
              speaker_id=r['speaker_id'],label=r['label'],task='transcribe') for i,r in enumerate(records)]
        write_jsonl('private/predictions.jsonl',rows)
        native=dict(status='completed',identity=self.config['assets']['identity'],requested_clips=2,completed_clips=2,
            cached_clips=0,computed_clips=2,worker_guard={'exit_code':0,'reason':None,'sampled_peak_rss_bytes':100},
            worker_progress={'status':'completed','metal_peak_allocated_bytes':100},
            predictions=[dict(id=r['id'],text=r['prediction']) for r in rows])
        write_json('private/batch/result.json',native)
        report=dict(status='completed',split='dev',model='qwen3-asr-0.6b',backend='mlx-qwen3-asr/metal',
            task='transcribe',condition='generic',translator=None,runtime_identity=self.config['assets']['identity'],
            benchmark_identity='benchmark',study_identity='study',clips=2,evaluation_digest=digest(['a','b']),
            private_output='private',asr_metrics=asr_metrics(rows))
        write_json('report.json',report);return records,report,native

    def test_real_empty_hypotheses_count_without_partial_quality(self):
        records,_,_=self.fixture()
        with patch.object(campaign,'selection',return_value=(records,records)),\
             patch.object(campaign,'benchmark_identity',return_value='benchmark'),patch.object(campaign,'study_identity',return_value='study'):
            report,proof=campaign.verify_study(self.config,'national-dev','report.json')
        self.assertEqual(proof['empty_hypotheses'],1)
        self.assertEqual(report['asr_metrics']['speaker_then_label_macro_normalized_wer'],.5)

    def test_missing_metal_or_partial_output_cannot_be_quality_ready(self):
        records,report,native=self.fixture()
        for failure in ('metal','partial','pin'):
            changed=json.loads(json.dumps(native))
            if failure=='metal':changed['worker_progress']['metal_peak_allocated_bytes']=0
            elif failure=='partial':changed['completed_clips']=1
            else:changed['identity']={'checkpoint':'different'}
            write_json('private/batch/result.json',changed)
            with self.subTest(failure=failure),patch.object(campaign,'selection',return_value=(records,records)),\
                 patch.object(campaign,'benchmark_identity',return_value='benchmark'),patch.object(campaign,'study_identity',return_value='study'):
                with self.assertRaisesRegex(ValueError,'resource proof'):
                    campaign.verify_study(self.config,'national-dev','report.json')


if __name__=='__main__':unittest.main()
