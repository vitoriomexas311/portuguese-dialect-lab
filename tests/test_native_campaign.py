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
    def test_process_table_read_has_bounded_timeout(self):
        from unittest.mock import Mock
        with patch.object(watchdog.subprocess,'run',return_value=Mock(stdout='')) as reader:
            self.assertEqual(watchdog.snapshot(),{})
        self.assertEqual(reader.call_args.kwargs['timeout'],2.)

    def test_permission_race_rechecks_and_recognizes_zombie_without_false_signal_claim(self):
        parent=node(91001,1,91001)
        zombie=dict(parent,state='Z')
        for after in ({91001:zombie},{}):
            with self.subTest(after='zombie' if after else 'gone'),\
                 patch.object(watchdog,'snapshot',side_effect=[{91001:parent},{91001:parent},after,after]),\
                 patch.object(watchdog.os,'killpg',side_effect=PermissionError(1,'race')) as kill:
                result=watchdog.cleanup({91001:parent},timeout_seconds=.2)
            self.assertTrue(result['complete']);self.assertFalse(result['surviving_owned_pids'])
            self.assertEqual(result['zombie_owned_pids'],list(after))
            self.assertEqual(result['groups_signalled'],[])
            self.assertEqual(result['signal_errors'][0]['outcome'],'gone_or_zombie')
            kill.assert_called_once()

    def test_live_permission_denied_is_structured_incomplete_not_success(self):
        parent=node(91001,1,91001)
        with patch.object(watchdog,'snapshot',return_value={91001:parent}),\
             patch.object(watchdog.os,'killpg',side_effect=PermissionError(1,'live inaccessible')):
            result=watchdog.cleanup({91001:parent},timeout_seconds=.01)
        self.assertFalse(result['complete']);self.assertEqual(result['surviving_owned_pids'],[91001])
        self.assertEqual(result['signal_errors'][0]['outcome'],'still_live')
        self.assertLess(result['wall_seconds'],1)

    def test_reused_pid_between_snapshots_is_never_signalled(self):
        parent=node(91001,1,91001);reused=dict(parent,born='different process')
        with patch.object(watchdog,'snapshot',side_effect=[{91001:parent},{91001:reused},{91001:reused}]),\
             patch.object(watchdog.os,'killpg') as kill:
            result=watchdog.cleanup({91001:parent},timeout_seconds=.2)
        kill.assert_not_called();self.assertTrue(result['complete'])
        self.assertEqual(result['signal_errors'][0]['error'],'unsafe_group_membership')

    def test_failed_snapshot_never_uses_stale_groups_for_best_effort_signal(self):
        parent=node(91001,1,91001)
        with patch.object(watchdog,'snapshot',side_effect=RuntimeError('no process table')),\
             patch.object(watchdog.os,'killpg') as kill:
            result=watchdog.cleanup({91001:parent},timeout_seconds=.01)
        kill.assert_not_called();self.assertFalse(result['complete']);self.assertFalse(result['snapshot_verified'])
        self.assertEqual(result['verification_errors'][0]['type'],'RuntimeError')

    def test_live_unkillable_root_returns_failure_without_blind_finally_signal(self):
        parent=node(91001,1,91001)
        from unittest.mock import Mock
        process=Mock(pid=91001);process.poll.return_value=None
        process.wait.side_effect=subprocess.TimeoutExpired('sleep',1)
        proof=dict(known={91001:parent},complete=False,groups_signalled=[],pids_signalled=[],
            signal_errors=[{'error':'PermissionError','outcome':'still_live'}],
            verification_errors=[],snapshot_verified=True,surviving_owned_pids=[91001],zombie_owned_pids=[])
        with tempfile.TemporaryDirectory() as directory,\
             patch.object(watchdog.subprocess,'Popen',return_value=process),\
             patch.object(watchdog,'snapshot',return_value={91001:parent}),\
             patch.object(watchdog,'cleanup',return_value=proof),patch.object(watchdog.os,'killpg') as kill:
            result=watchdog.run(['sleep'],None,None,environment={},timeout_seconds=-1,
                rss_limit_bytes=100,checkpoint=Path(directory)/'watch.json')
        self.assertEqual(result['status'],'failed_cleanup_incomplete')
        self.assertIsNone(result['process_exit_code']);self.assertEqual(result['surviving_owned_pids'],[91001])
        kill.assert_not_called();process.wait.assert_called_once_with(timeout=1.)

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
