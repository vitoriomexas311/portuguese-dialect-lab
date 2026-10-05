"""Watchdog controls use dummy processes only, never model/audio inference."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from ptdialect.checkpoint_probe import probe


class ProbeControls(unittest.TestCase):
    def test_rejects_weakened_resource_gates(self):
        for limits in ({'timeout': 301}, {'memory_gib': 11}, {'timeout': 0}):
            with self.assertRaises(ValueError):
                probe('unused', 'unused', 'unused', **limits)

    def test_memory_stop_preserves_explicit_failed_evidence_without_models(self):
        child = SimpleNamespace(pid=987654, poll=lambda: None, wait=lambda: -9)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'probe.json'
            with patch('ptdialect.checkpoint_probe.subprocess.Popen', return_value=child) as start, \
                 patch('ptdialect.checkpoint_probe.subprocess.run', return_value=SimpleNamespace(stdout=str(11 * 1024 * 1024))), \
                 patch('ptdialect.checkpoint_probe.os.killpg') as kill:
                result = probe('unused', output, Path(directory) / 'cache')
            self.assertEqual(result['status'], 'probe_failed')
            self.assertEqual(result['gate']['reason'], 'sampled_memory_limit')
            self.assertFalse(result['quality_evaluated'])
            self.assertTrue(output.exists())
            kill.assert_called_once()
            self.assertEqual(start.call_args.kwargs['env']['HF_HUB_OFFLINE'], '1')
            with self.assertRaises(FileExistsError):
                probe('unused', output, 'unused')


if __name__ == '__main__':
    unittest.main()
