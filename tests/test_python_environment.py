import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
import venv
from unittest.mock import patch

from ptdialect.python_environment import child_environment,clean_python_environment


class PythonEnvironmentControls(unittest.TestCase):
    def test_nested_scopes_restore_exact_caller_environment_even_on_error(self):
        with patch.dict(os.environ,{'PYTHONPATH':'project-src','PYTHONHOME':'custom-home','OTHER_SETTING':'preserved'}):
            with self.assertRaisesRegex(RuntimeError,'fixture'):
                with clean_python_environment():
                    self.assertNotIn('PYTHONPATH',os.environ);self.assertNotIn('PYTHONHOME',os.environ)
                    with clean_python_environment():self.assertEqual(os.environ['OTHER_SETTING'],'preserved')
                    raise RuntimeError('fixture')
            self.assertEqual(os.environ['PYTHONPATH'],'project-src');self.assertEqual(os.environ['PYTHONHOME'],'custom-home')

    def test_child_environment_removes_both_keys_without_mutating_source(self):
        parent={'PYTHONPATH':'project','PYTHONHOME':'home','HF_HUB_OFFLINE':'1'}
        self.assertEqual(child_environment(parent),{'HF_HUB_OFFLINE':'1'})
        self.assertEqual(parent['PYTHONPATH'],'project');self.assertEqual(parent['PYTHONHOME'],'home')

    def test_real_stdlib_distribution_discovery_restores_frozen23_despite_project_egg_info(self):
        # An empty stdlib-only temporary interpreter,23 synthetic frozen package
        # metadata directories, and an extra editable project. No pip/model/MLX.
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);environment=root/'isolated';venv.EnvBuilder(with_pip=False,symlinks=True).create(environment)
            packages=next(environment.glob('lib/python*/site-packages'))
            for index in range(23):
                dist=packages/f'frozen_fixture_{index}-1.0.dist-info';dist.mkdir()
                (dist/'METADATA').write_text(f'Metadata-Version: 2.1\nName: frozen-fixture-{index}\nVersion: 1.0\n')
            project=root/'src';dist=project/'portuguese_dialect_lab.egg-info';dist.mkdir(parents=True)
            (dist/'PKG-INFO').write_text('Metadata-Version: 2.1\nName: portuguese-dialect-lab\nVersion: 0.1.0\n')
            command=[str(environment/'bin/python'),'-c',
                "import json;from importlib.metadata import distributions;print(json.dumps({d.metadata['Name']:d.version for d in distributions()},sort_keys=True))"]
            base=dict(child_environment(),PYTHONNOUSERSITE='1')
            frozen=json.loads(subprocess.check_output(command,env=base,text=True,timeout=10))
            poisoned=dict(base,PYTHONPATH=str(project))
            observed=json.loads(subprocess.check_output(command,env=poisoned,text=True,timeout=10))
            self.assertEqual(len(frozen),23);self.assertEqual(len(observed),24)
            self.assertEqual(observed['portuguese-dialect-lab'],'0.1.0')
            poisoned['PYTHONHOME']='nonexistent-home-that-must-not-reach-child'
            restored=json.loads(subprocess.check_output(command,env=child_environment(poisoned),text=True,timeout=10))
            self.assertEqual(restored,frozen)


if __name__=='__main__':unittest.main()
