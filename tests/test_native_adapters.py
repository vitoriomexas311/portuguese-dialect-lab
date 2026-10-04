"""Native adapters are exercised with mocked model wrappers, never actual ASR."""
import concurrent.futures
import json
import tempfile
import threading
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from ptdialect import native_adapters as native


class NativeAdapterControls(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.addCleanup(self.temporary.cleanup)
        self.model = dict(model_id='mock/model', revision='a' * 40, sha256='b' * 64)
        self.whisper_runtime = dict(source_revision='c' * 40, binary_sha256='d' * 64, library_sha256={'mock': 'e'})
        self.parakeet_runtime = dict(revision='f' * 40, binary_sha256='g' * 64, library_sha256={'mock': 'h'})
        self.stack.enter_context(patch.object(native.cpp_runtime, 'build_identity', return_value=self.whisper_runtime))
        self.model_validator = self.stack.enter_context(patch.object(native.cpp_runtime, 'model_identity', return_value=self.model))
        self.stack.enter_context(patch.object(native.nemo_runtime, 'build_identity', return_value=self.parakeet_runtime))
        self.stack.enter_context(patch.object(native.nemo_runtime, 'model_identity', return_value=self.model))
        self.observed = []
        self.whisper = self.stack.enter_context(patch.object(native.cpp_runtime, 'transcribe_batch', side_effect=self.fake_whisper))
        self.parakeet = self.stack.enter_context(patch.object(native.nemo_runtime, 'transcribe_batch', side_effect=self.fake_parakeet))

    def report(self, runtime, **changes):
        result = dict(status='completed', process_exit_code=0, model=self.model, runtime=runtime,
                      device_requested='metal', metal_acceleration_claim=True,
                      predictions=[{'text': 'MOCK TRANSCRIPT ONLY'}])
        result.update(changes)
        return result

    def fake_whisper(self, paths, output, **kwargs):
        values, rate = sf.read(paths[0], dtype='float32')
        info = sf.info(paths[0])
        self.observed.append((values, rate, info.subtype, kwargs, output))
        return self.report(self.whisper_runtime)

    def fake_parakeet(self, paths, output, **kwargs):
        self.observed.append((paths, output, kwargs))
        return self.report(self.parakeet_runtime)

    def adapter(self, **kwargs):
        return native.NativeWhisperAdapter('medium', evidence_root=self.root, **kwargs)

    def test_float_working_copy_prompt_and_preserved_evidence(self):
        adapter = self.adapter(beam_size=5)
        audio = np.linspace(-.4, .4, 16000, dtype=np.float32)
        self.assertEqual(adapter.transcribe(audio, prompt='explicit experiment prompt'), 'MOCK TRANSCRIPT ONLY')
        values, rate, subtype, options, output = self.observed[0]
        np.testing.assert_array_equal(values, audio)
        self.assertEqual((rate, subtype), (16000, 'FLOAT'))
        self.assertEqual(options['prompt'], 'explicit experiment prompt')
        self.assertEqual(options['beam_size'], 5)
        self.assertEqual(options['task'], 'transcribe')
        self.assertIsNone(adapter.load_seconds)
        self.assertIn('lazy', adapter.identity['context_lifetime'])
        self.model_validator.assert_called_once_with('medium', adapter.model_dir, download=False)
        adapter.close()
        directory = Path(adapter.calls[0]['directory'])
        self.assertTrue((directory / 'input.float.wav').exists())
        self.assertEqual(json.loads((directory / 'adapter-call.json').read_text())['status'], 'completed')
        with self.assertRaises(native.NativeAdapterError):
            adapter.transcribe(audio)

    def test_audio_validation_and_exact_thirty_second_boundary(self):
        adapter = self.adapter()
        invalid = [np.zeros(0, dtype=np.float32), np.zeros(480001, dtype=np.float32),
                   np.array([np.nan], dtype=np.float32), np.array([np.inf], dtype=np.float32),
                   np.zeros((2, 4), dtype=np.float32), np.zeros(4, dtype=np.int16), [0.0]]
        for audio in invalid:
            with self.subTest(shape=getattr(audio, 'shape', None)):
                with self.assertRaises(ValueError):
                    adapter.transcribe(audio)
        self.whisper.assert_not_called()
        adapter.transcribe(np.zeros(480000, dtype=np.float32))
        self.assertEqual(len(self.observed[0][0]), 480000)
        adapter.close()

    def test_pin_mismatch_rejected_without_a_model_process(self):
        pins = dict(model_id='wrong/model', revision='a' * 40, sha256='b' * 64, source_revision='c' * 40)
        with self.assertRaisesRegex(ValueError, 'pin mismatch'):
            self.adapter(pins=pins)
        with self.assertRaises(ValueError):
            self.adapter(pins={})
        self.whisper.assert_not_called()
        valid = dict(pins, model_id='mock/model')
        adapter = self.adapter(pins=valid)
        changed = dict(self.model, sha256='changed')
        self.whisper.side_effect = lambda *a, **kw: self.report(self.whisper_runtime, model=changed)
        with self.assertRaises(ValueError):
            adapter.transcribe(np.zeros(16000, dtype=np.float32))
        self.assertEqual(adapter.calls[0]['status'], 'failed')

    def test_failed_native_run_and_unverified_gpu_do_not_fallback(self):
        adapter = self.adapter()
        self.whisper.side_effect = lambda *a, **kw: self.report(self.whisper_runtime, status='timed_out', process_exit_code=None)
        with self.assertRaises(native.NativeAdapterError):
            adapter.transcribe(np.zeros(16000, dtype=np.float32))
        self.whisper.side_effect = lambda *a, **kw: self.report(self.whisper_runtime, metal_acceleration_claim=False)
        with self.assertRaisesRegex(native.NativeAdapterError, 'no silent CPU fallback'):
            adapter.transcribe(np.zeros(16000, dtype=np.float32))
        self.parakeet.assert_not_called()
        self.assertEqual(len(adapter.calls), 2)
        adapter.close()

    def test_close_waits_for_model_wrapper_to_finish(self):
        started, release, closed = threading.Event(), threading.Event(), threading.Event()
        adapter = self.adapter()
        def blocked(*args, **kwargs):
            started.set()
            self.assertTrue(release.wait(2))
            return self.report(self.whisper_runtime)
        self.whisper.side_effect = blocked
        def close():
            adapter.close()
            closed.set()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            pending = pool.submit(adapter.transcribe, np.zeros(16000, dtype=np.float32))
            self.assertTrue(started.wait(1))
            closing = pool.submit(close)
            self.assertFalse(closed.wait(.05))
            release.set()
            self.assertEqual(pending.result(2), 'MOCK TRANSCRIPT ONLY')
            closing.result(2)
        self.assertTrue(closed.is_set())
        self.assertEqual(adapter.calls[0]['status'], 'completed')

    def test_parakeet_rejects_prompts_and_direct_translation(self):
        with self.assertRaisesRegex(ValueError, 'ASR only'):
            native.NativeParakeetAdapter(task='translate', evidence_root=self.root)
        adapter = native.NativeParakeetAdapter(evidence_root=self.root)
        with self.assertRaisesRegex(ValueError, 'prompting is unsupported'):
            adapter.transcribe(np.zeros(16000, dtype=np.float32), prompt='dialect')
        self.parakeet.assert_not_called()
        adapter.transcribe(np.zeros(16000, dtype=np.float32))
        self.assertEqual(self.parakeet.call_count, 1)
        adapter.close()
        with self.assertRaises(ValueError):
            native.NativeWhisperAdapter('large-v3-turbo', task='translate', evidence_root=self.root)

    def test_factory_whitelist_and_explicit_candidates(self):
        with patch.object(native, 'NativeWhisperAdapter') as whisper, patch.object(native, 'NativeParakeetAdapter') as parakeet:
            result = native.create_native_adapter(dict(backend='whisper.cpp', model='medium', device='metal', beam_size=5))
            self.assertIs(result, whisper.return_value)
            whisper.assert_called_once_with('medium', beam_size=5, device='metal')
            native.create_native_adapter(dict(backend='nemo', model='parakeet', device='metal'))
            parakeet.assert_called_once_with(device='metal')
            for candidate in [dict(backend='torch', model='medium'), dict(backend='nemo', model='medium'),
                              dict(backend='nemo', model='parakeet', beam_size=5),
                              dict(backend='whisper.cpp', model='medium', unvalidated_option=True)]:
                with self.subTest(candidate=candidate):
                    with self.assertRaises(ValueError):
                        native.create_native_adapter(candidate)
