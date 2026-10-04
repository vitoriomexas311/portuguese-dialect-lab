"""Regression controls for source-backed native GPU evidence, without model execution."""
import unittest
from ptdialect.nemo_runtime import metal_backend_proof


class NativeMetalEvidence(unittest.TestCase):
    def test_asr_summary_and_verbose_initialization_are_valid_proof(self):
        actual = '[asr] model=parakeet-tdt-0.6b-v3.oss-align.q8_0 head=tdt backend=MTL0\n'
        selected, evidence = metal_backend_proof(actual)
        self.assertTrue(selected)
        self.assertEqual(evidence, [actual.strip()])
        self.assertTrue(metal_backend_proof('Using GPU backend: MTL0\n')[0])

    def test_availability_or_requested_device_cannot_prove_execution(self):
        for line in ['GPU name: MTL0 (Apple M1)\n', 'requested device metal\n',
                     '[asr] model=parakeet head=tdt backend=CPU\n']:
            with self.subTest(log=line):
                self.assertFalse(metal_backend_proof(line)[0])


if __name__ == '__main__':
    unittest.main()
