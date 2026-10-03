import json
import tempfile
import unittest
from pathlib import Path
from ptdialect.hypothesis_jobs import merge
from ptdialect.io import write_jsonl, read_jsonl


class HypothesisMergeControls(unittest.TestCase):
    def test_only_hypotheses_are_copied_never_foreign_reference_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, hyp, out = [Path(tmp) / x for x in ('base.jsonl', 'hyp.jsonl', 'out.jsonl')]
            row = dict(id='x', audio_sha256='same', duration=4, label='source', text='gold')
            write_jsonl(base, [row])
            write_jsonl(hyp, [dict(row, label='foreign', text='wrong', asr_text='machine', asr_text_provenance={'model_id': 'test'})])
            merge(base, hyp, out, 'asr_text')
            result = read_jsonl(out)[0]
            self.assertEqual((result['label'], result['text'], result['asr_text']), ('source', 'gold', 'machine'))

    def test_mismatched_audio_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, hyp, out = [Path(tmp) / x for x in ('base.jsonl', 'hyp.jsonl', 'out.jsonl')]
            row = dict(id='x', audio_sha256='original', duration=4)
            write_jsonl(base, [row])
            write_jsonl(hyp, [dict(row, audio_sha256='different', phones='p', phones_provenance={})])
            with self.assertRaises(ValueError):
                merge(base, hyp, out, 'phones')


if __name__ == '__main__':
    unittest.main()
