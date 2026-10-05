"""The actual padding mask must survive preprocessing and reach generation."""
import contextlib
import unittest
from types import SimpleNamespace
from ptdialect.downstream import ASRAdapter


class MaskForwarding(unittest.TestCase):
    def test_requests_and_forwards_processor_mask(self):
        mask = SimpleNamespace(to=lambda device: 'real-padding-mask')
        features = SimpleNamespace(to=lambda device: 'mel-features')
        calls = []

        class Processor:
            def __call__(self, audio, **kwargs):
                calls.append(kwargs)
                return {'input_features': features, 'attention_mask': mask}

            def batch_decode(self, result, **kwargs):
                return [' decoded ']

        def generate(**kwargs):
            self.assertEqual(kwargs['attention_mask'], 'real-padding-mask')
            self.assertEqual(kwargs['language'], 'portuguese')
            return ['ids']

        adapter = ASRAdapter.__new__(ASRAdapter)
        adapter.processor, adapter.model = Processor(), SimpleNamespace(generate=generate)
        adapter.name, adapter.task, adapter.device = 'whisper-small', 'transcribe', 'cpu'
        adapter.torch = SimpleNamespace(inference_mode=contextlib.nullcontext)
        self.assertEqual(adapter.transcribe([0.1]), 'decoded')
        self.assertTrue(calls[0]['return_attention_mask'])


if __name__ == '__main__':
    unittest.main()
