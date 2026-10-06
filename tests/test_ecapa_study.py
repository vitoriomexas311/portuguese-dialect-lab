"""Allocation/offline pin and independent watchdog controls; no speech models."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from ptdialect.ecapa_study import (PIN, REPO, require_allocation, verify_cached_files,
                                   supervise, forecast, run)


class EcapaStudyTests(unittest.TestCase):
    def test_missing_allocation_blocks_before_preflight_or_import(self):
        with patch('ptdialect.ecapa_study.preflight', side_effect=AssertionError('must not enter')):
            for mode in ('smoke','fine','national'):
                with self.assertRaisesRegex(ValueError,'allocation'):run(mode)
        with self.assertRaises(ValueError):require_allocation(True,' ')

    def test_pinned_and_main_files_both_must_match(self):
        with tempfile.TemporaryDirectory() as folder:
            snapshot=Path(folder)/PIN;snapshot.mkdir();path=snapshot/'config.json';path.write_bytes(b'original')
            stage={'repo':REPO,'revision':PIN,'files':[{'file':'config.json','bytes':8,'sha256':hashlib.sha256(b'original').hexdigest()}]}
            refs=[]
            def resolve(name,ref):refs.append(ref);return path
            self.assertTrue(verify_cached_files(stage,resolve)[0]['pin_and_main_verified'])
            self.assertEqual(refs,[PIN,'main'])
            wrong=Path(folder)/('a'*40);wrong.mkdir();(wrong/'config.json').write_bytes(b'original')
            with self.assertRaisesRegex(ValueError,'mismatch'):
                verify_cached_files(stage,lambda name,ref:path if ref==PIN else wrong/name)
            path.write_bytes(b'modified')
            with self.assertRaisesRegex(ValueError,'mismatch'):verify_cached_files(stage,resolve)

    def test_external_watchdog_kills_timeout_and_memory_processes(self):
        with tempfile.TemporaryDirectory() as folder:
            command=[sys.executable,'-c','import time;time.sleep(5)']
            timed=supervise(command,Path(folder)/'timeout.log',.1)
            self.assertEqual(timed['guard_status'],'timed_out')
            self.assertNotEqual(timed['exit_code'],0)
            memory=supervise(command,Path(folder)/'memory.log',5,memory_limit=1)
            self.assertEqual(memory['guard_status'],'failed_memory_guard')
            self.assertNotEqual(memory['exit_code'],0)

    def test_monitor_exception_terminates_child(self):
        with tempfile.TemporaryDirectory() as folder, patch('ptdialect.ecapa_study.process_tree_rss',side_effect=RuntimeError('monitor failed')):
            with self.assertRaisesRegex(RuntimeError,'monitor failed'):
                supervise([sys.executable,'-c','import time;time.sleep(5)'],Path(folder)/'log',5)

    def test_forecast_requires_real_computed_inference_and_fixed_budget(self):
        smoke={'feature_event':{'computed':2,'model_load_seconds':2.,'inference_seconds':1.,'processed_audio_seconds':20.}}
        checks={'cohorts':{'fine':{'cropped_manifest_audio_seconds':100.,'feature_rows':20},'national':{'cropped_manifest_audio_seconds':200.,'feature_rows':30}}}
        result=forecast(smoke,checks)
        self.assertAlmostEqual(result['combined_fine_national_estimated_seconds'],60.5)
        self.assertTrue(result['planning_gate_passed'])
        smoke['feature_event']['computed']=0
        with self.assertRaisesRegex(ValueError,'genuine'):forecast(smoke,checks)


if __name__=='__main__':unittest.main()
