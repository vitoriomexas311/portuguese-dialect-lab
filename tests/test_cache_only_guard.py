"""Operational cache-only lock bypass is permitted only with extraction denied."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from ptdialect import features,mlx_features

spec=importlib.util.spec_from_file_location('d36_cache_guard',Path(__file__).resolve().parents[1]/'scripts/d36_national_cache_only.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class CacheOnlyGuardControls(unittest.TestCase):
    def test_cached_read_bypasses_lock_and_restores_originals(self):
        originals=(features._model_lock,features._FrozenEncoder,features._audio,mlx_features._execute)
        def experiment(*args,**kwargs):
            for _ in range(3):
                with features._model_lock('unused'):pass
            return {'status':'completed'},'fixture-result.json'
        with tempfile.TemporaryDirectory() as directory,patch.object(module,'experiment',side_effect=experiment):
            path=Path(directory)/'proof.json'
            self.assertTrue(module.worker(path))
            proof=json.loads(path.read_text())
        self.assertEqual(proof['forbidden_calls'],{})
        self.assertEqual(proof['scoped_read_only_lock_bypasses'],3)
        self.assertEqual((features._model_lock,features._FrozenEncoder,features._audio,mlx_features._execute),originals)

    def test_all_three_extraction_endpoints_stay_denied_inside_bypass(self):
        def experiment(*args,**kwargs):
            with features._model_lock('unused'):
                for call in (features._FrozenEncoder,features._audio,mlx_features._execute):
                    with self.assertRaisesRegex(RuntimeError,'guard forbids'):call()
            return {'status':'failed'},'fixture-result.json'
        with tempfile.TemporaryDirectory() as directory,patch.object(module,'experiment',side_effect=experiment):
            path=Path(directory)/'proof.json'
            self.assertFalse(module.worker(path))
            proof=json.loads(path.read_text())
        self.assertEqual(proof['forbidden_calls'],{'_FrozenEncoder':1,'_audio':1,'mlx_execute':1})


if __name__=='__main__':unittest.main()
