"""Model-free nested-session cleanup, immutable resumption and narrow evidence commits."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from ptdialect import native_campaign as campaign, native_campaign_watchdog as watchdog


def node(pid,parent,group,born='old',rss=1):
    return dict(pid=pid,parent=parent,group=group,born=born,rss_bytes=rss,state='S')


class TreeControls(unittest.TestCase):
    def test_nested_new_sessions_remain_owned_and_unrelated_reused_pids_do_not(self):
        rows={10:node(10,1,10),20:node(20,10,20),30:node(30,20,20),99:node(99,1,99)}
        known=watchdog.owned(rows,10,{})
        self.assertEqual(set(known),{10,20,30})
        orphan={20:node(20,1,20),30:node(30,20,20),10:node(10,1,10,born='reused')}
        self.assertEqual(set(watchdog.owned(orphan,10,known)),{20,30})

    def test_real_lightweight_nested_session_timeout_leaves_no_owned_live_process(self):
        # Two sleeping Python processes, no model/framework imports or inference.
        code="import subprocess,sys,time;subprocess.Popen([sys.executable,'-c','import time;time.sleep(20)'],start_new_session=True);time.sleep(20)"
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with (root/'out').open('w') as out,(root/'err').open('w') as err:
                result=watchdog.run([sys.executable,'-c',code],out,err,environment=os.environ.copy(),
                        timeout_seconds=.7,rss_limit_bytes=1024**3,checkpoint=root/'watch.json')
            self.assertEqual(result['status'],'timed_out')
            self.assertGreaterEqual(result['processes_observed'],2)
            self.assertGreaterEqual(len(result['owned_groups_killed']),2)
            self.assertFalse(result['surviving_owned_pids'])


class CampaignControls(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.original=Path.cwd();os.chdir(self.tmp.name);self.addCleanup(os.chdir,self.original)
        self.config_file=Path('config.json');self.config_file.write_text('{}')
        self.state_path=Path('.artifacts/native-campaigns/fixture/state.json');self.state_path.parent.mkdir(parents=True)
        self.config={'generic':{'job_ids':['national-small','fine5-small']}}

    def state(self,attempts):
        value={'campaign_id':'fixture','config_sha256':campaign.queue.sha(self.config_file),'attempts':attempts}
        campaign.write_json(self.state_path,value);return value

    def test_resume_runs_only_remaining_jobs_without_replaying_completed_probe(self):
        self.state([dict(stage='probe',status='completed',committed=True,files={}),
                    dict(stage='national-small',status='completed',committed=True,files={})])
        calls=[]
        def execute(config,plan,state,path,stage):
            calls.append(stage);state['attempts'].append(dict(stage=stage,status='completed',committed=True,commit='new',files={}))
            return {'status':'completed'}
        with patch.object(campaign,'committed_config',return_value=(self.config,{})), \
             patch.object(campaign.subprocess,'check_output',return_value='codex/fixture\n'), \
             patch.object(campaign,'execute_attempt',side_effect=execute):
            campaign.run(self.config_file,'fixture',max_stages=9)
        self.assertEqual(calls,['fine5-small'])

    def test_uncommitted_attempt_blocks_next_model_if_commit_fails(self):
        self.state([dict(stage='probe',status='completed',committed=False,files={})])
        with patch.object(campaign,'committed_config',return_value=(self.config,{})), \
             patch.object(campaign.subprocess,'check_output',return_value='codex/fixture\n'), \
             patch.object(campaign,'ensure_commit',side_effect=ValueError('commit failed')), \
             patch.object(campaign,'execute_attempt') as model:
            with self.assertRaisesRegex(ValueError,'commit failed'):
                campaign.run(self.config_file,'fixture')
            model.assert_not_called()

    def test_failed_attempt_requires_explicit_retry_without_overwrite(self):
        self.state([dict(stage='probe',status='failed',committed=True,files={})])
        with patch.object(campaign,'committed_config',return_value=(self.config,{})), \
             patch.object(campaign.subprocess,'check_output',return_value='codex/fixture\n'), \
             patch.object(campaign,'execute_attempt') as model:
            with self.assertRaisesRegex(ValueError,'explicit retry'):
                campaign.run(self.config_file,'fixture')
            model.assert_not_called()

    def test_recovery_of_stale_attempt_is_metadata_only_and_not_success(self):
        self.state([dict(stage='probe',number=1,status='running',committed=False,before_asr_files=[],
                         watchdog_checkpoint='missing.json',private_output='.artifacts/private')])
        with patch.object(campaign,'committed_config',return_value=(self.config,{})), \
             patch.object(campaign,'ensure_commit') as commit,patch.object(campaign,'revision',return_value='fixture-code'), \
             patch.object(campaign.subprocess,'check_output',return_value='codex/fixture\n'),patch.object(watchdog,'run') as model:
            result=campaign.recover(self.config_file,'fixture')
            self.assertEqual(result['attempts'][0]['status'],'failed')
            event=json.loads(Path(result['attempts'][0]['event']).read_text())
            self.assertEqual(event['quality_status'],'unaccepted_interrupted_attempt')
            commit.assert_called_once();model.assert_not_called()

    def test_live_interrupted_descendants_prevent_recovery_or_new_models(self):
        Path('watch.json').write_text('{}')
        self.state([dict(stage='probe',number=1,status='running',committed=False,before_asr_files=[],
                         watchdog_checkpoint='watch.json',private_output='.artifacts/private')])
        with patch.object(campaign,'committed_config',return_value=(self.config,{})), \
             patch.object(watchdog,'live_recorded',return_value=[123]),patch.object(campaign,'ensure_commit') as commit, \
             patch.object(campaign.subprocess,'check_output',return_value='codex/fixture\n'):
            with self.assertRaisesRegex(ValueError,'still live'):
                campaign.recover(self.config_file,'fixture')
            commit.assert_not_called()

    def test_evidence_commit_preserves_unrelated_staged_owner_changes(self):
        subprocess.run(['git','init','-b','codex/fixture'],check=True,capture_output=True)
        for key,value in [('user.name','Fixture'),('user.email','fixture@example.invalid')]:
            subprocess.run(['git','config',key,value],check=True)
        Path('owner.txt').write_text('original');subprocess.run(['git','add','owner.txt'],check=True)
        subprocess.run(['git','commit','-m','initial'],check=True,capture_output=True)
        Path('owner.txt').write_text('owner staged change');subprocess.run(['git','add','owner.txt'],check=True)
        path=Path('results/native-campaign/fixture/event.json');campaign.write_json(path,{'status':'failed','quality_metrics':'not_run'})
        commit=campaign.commit_files([path.as_posix()],'research: metadata fixture')
        self.assertEqual(subprocess.check_output(['git','show',f'{commit}:owner.txt'],text=True),'original')
        self.assertIn('owner.txt',subprocess.check_output(['git','diff','--cached','--name-only'],text=True))
        self.assertEqual(Path('owner.txt').read_text(),'owner staged change')
        with self.assertRaisesRegex(ValueError,'private'):
            campaign.metadata_only({'reference_en':'forbidden gold'})


if __name__=='__main__':unittest.main()
