"""Immutable original JSONL prefix and TRAIN-only append safety."""
import json
from pathlib import Path
import tempfile
import unittest
from ptdialect.training_augmentation import write_prefixed


class TrainingAugmentationTests(unittest.TestCase):
    def test_byte_prefix_order_and_splits_are_exact(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);old=root/'old.jsonl';new=root/'new.jsonl'
            # Deliberately noncanonical whitespace and Unicode must survive.
            prefix=(' {"id":"old", "speaker_id":"a", "recording_id":"a", "split":"dev", "text":"olá"}  \n').encode()
            old.write_bytes(prefix)
            added=[dict(id='new',speaker_id='b',recording_id='b',split='train')]
            report=write_prefixed(old,added,new)
            self.assertEqual(old.read_bytes(),prefix)
            self.assertTrue(new.read_bytes().startswith(prefix))
            self.assertEqual(report['original_prefix_bytes'],len(prefix))
            rows=[json.loads(line) for line in new.read_text().splitlines()]
            self.assertEqual([r['split'] for r in rows],['dev','train'])
            with self.assertRaises(FileExistsError):write_prefixed(old,added,new)
            with self.assertRaises(FileExistsError):write_prefixed(old,added,old)

    def test_nontrain_append_or_crosssplit_group_leakage_fails_atomically(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);old=root/'old.jsonl';new=root/'new.jsonl'
            old.write_text(json.dumps(dict(id='old',speaker_id='same',recording_id='same',split='test'))+'\n')
            for added in ([dict(id='new',speaker_id='x',recording_id='x',split='dev')],
                          [dict(id='new',speaker_id='same',recording_id='same',split='train')]):
                with self.assertRaises(ValueError):write_prefixed(old,added,new)
                self.assertFalse(new.exists())
                self.assertFalse(Path(str(new)+'.part').exists())

    def test_incomplete_original_line_blocks(self):
        with tempfile.TemporaryDirectory() as folder:
            old=Path(folder)/'old';old.write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError,'newline'):write_prefixed(old,[],Path(folder)/'new')


if __name__=='__main__':unittest.main()
