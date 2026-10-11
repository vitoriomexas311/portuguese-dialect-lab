import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ptdialect import asr_evidence_index as index
from ptdialect.io import write_json


class AcceptedEvidenceControls(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        previous=Path.cwd();os.chdir(self.temporary.name);self.addCleanup(os.chdir,previous)
        for model in index.controller.CANDIDATES:
            qwen=model=='qwen3-asr-0.6b';directory='qwen-asr-campaign' if qwen else 'native-campaign'
            report=f'results/asr/{model}.json'
            write_json(report,dict(model=model,status='completed',split='dev',condition='generic',task='transcribe',translator=None))
            write_json(f'results/{directory}/fixture/{model}.json',dict(status='completed',stage='national-dev' if qwen else 'national-'+model,asr_evidence=report))

    def reader(self,path):return json.loads(Path(path).read_text())

    def test_only_all_five_accepted_stage_reports_are_indexed(self):
        with patch.object(index,'read_committed_json',side_effect=self.reader):
            self.assertEqual(len(index.accepted_reports('national','fixture','fixture')),5)
            Path('results/qwen-asr-campaign/fixture/qwen3-asr-0.6b.json').unlink()
            with self.assertRaisesRegex(ValueError,'All five'):index.accepted_reports('national','fixture','fixture')

    def test_duplicate_accepted_run_cannot_be_chosen_by_favorable_score(self):
        write_json('results/native-campaign/fixture/duplicate.json',dict(status='completed',stage='national-small',asr_evidence='results/asr/small.json'))
        with patch.object(index,'read_committed_json',side_effect=self.reader),self.assertRaisesRegex(ValueError,'Multiple accepted'):
            index.accepted_reports('national','fixture','fixture')


if __name__=='__main__':unittest.main()
