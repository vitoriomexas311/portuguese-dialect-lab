"""Orchestration controls use real audio I/O and mocked ML adapters; no quality claims."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import soundfile as sf

from ptdialect import inference as module


class ConstantDetector:
    classes_ = np.array([0, 1])

    def predict_proba(self, X):
        return np.array([[.9, .1]])


class InferenceControls(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.audio = self.root / 'sixty-five-seconds.wav'
        tone = .1 * np.sin(2 * np.pi * 440 * np.arange(65 * 8000) / 8000)
        sf.write(self.audio, np.column_stack([tone, tone]).astype(np.float32), 8000)
        self.artifact = dict(estimator=ConstantDetector(), labels=['A', 'B'], feature='mfcc',
                             duration=5, code_commit='mock-training', training_digest='mock-digest',
                             feature_revisions={})
        self.model = self.root / 'detector.joblib'
        self.events = []
        self.active = None
        self.seen_features = []

    def tearDown(self):
        self.temporary.cleanup()

    def speech(self, name, *, device='cpu', revision=None):
        owner = self
        self.assertIsNone(self.active, 'overlapping substantial model lifetimes')
        self.active = 'speech'
        self.events.append(('speech_open', name, revision))

        class Adapter:
            identity = {'model_id': 'MOCK:' + name, 'revision': revision or 'mock'}
            load_seconds = 0

            def transcribe(self, y, prompt=None):
                owner.events.append(('decode', len(y), prompt))
                return 'mock Portuguese hypothesis'

            def close(self):
                owner.events.append(('speech_close',))
                owner.active = None
        return Adapter()

    def translator(self, name, *, device='cpu', revision=None):
        owner = self
        self.assertIsNone(self.active, 'translator loaded before speech released')
        self.active = 'translation'
        self.events.append(('translation_open',))

        class Adapter:
            identity = {'model_id': 'MOCK:translation', 'revision': 'mock'}
            load_seconds = 0

            def translate(self, text):
                return 'mock English hypothesis'

            def close(self):
                owner.events.append(('translation_close',))
                owner.active = None
        return Adapter()

    def features(self, records, name, cache):
        self.assertIsNone(self.active, 'provisional decoder not released before encoder')
        self.assertFalse({'label', 'text', 'english'} & records[0].keys())
        self.seen_features.append((name, records[0], dict(module.features.MODEL_REVISIONS)))
        return np.zeros((1, 140)), [records[0]['id']]

    def infer(self, name, **kwargs):
        joblib.dump(self.artifact, self.model)
        with patch.object(module, 'ASRAdapter', side_effect=self.speech), \
             patch.object(module, 'TranslationAdapter', side_effect=self.translator), \
             patch.object(module, 'build_features', side_effect=self.features):
            return module.run(self.audio, self.model, self.root / name, **kwargs)

    def test_full_file_coverage_resampling_and_serial_models(self):
        chunks = list(module.iter_audio_chunks(self.audio))
        self.assertEqual([(s, e, len(y)) for s, e, y in chunks],
                         [(0, 30, 480000), (30, 60, 480000), (60, 65, 80000)])
        result = self.infer('full.json', translator='opusmt')
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['audio_duration'], 65)
        self.assertEqual([(r['start'], r['end']) for r in result['chunks']], [(0, 30), (30, 60), (60, 65)])
        self.assertFalse(result['conditioning']['conditioning_validated'])
        self.assertEqual(result['detection']['calibration']['status'], 'uncalibrated')
        self.assertLess(self.events.index(('speech_close',)), self.events.index(('translation_open',)))
        self.assertIsNone(self.active)

    def test_silence_abstains_and_never_calls_a_speech_decoder(self):
        sf.write(self.audio, np.zeros((65 * 8000, 2), dtype=np.float32), 8000)
        result = self.infer('silence.json')
        self.assertEqual(result['status'], 'completed')
        self.assertIsNone(result['detection']['label'])
        self.assertTrue(result['detection']['signal_quality']['numerical_silence'])
        self.assertFalse(any(e[0] == 'decode' for e in self.events))
        self.assertTrue(all(c['portuguese'] == '' for c in result['chunks']))

    def test_detection_skips_silent_intro_and_retains_exact_source_bounds(self):
        y, sr = sf.read(self.audio, always_2d=True)
        y[:10 * sr] = 0
        sf.write(self.audio, y, sr)
        result = self.infer('intro.json')
        self.assertEqual(result['detector']['detection_window'], [10, 15])
        self.assertEqual(self.seen_features[0][1]['start'], 10)
        self.assertEqual(self.seen_features[0][1]['end'], 15)

    def test_frozen_native_policy_uses_selected_runtime_before_serial_translation(self):
        from test_pipeline_policy import candidate
        from ptdialect.downstream import TRANSLATION_MODELS
        evidence = self.root / 'dev.json'
        evidence.write_text(json.dumps(dict(status='completed', split='dev', run_id='mock-dev',
                                            human_english_provenance_enabled=True,
                                            translation_metrics={'chrf_plus_plus': 10})))
        path = self.root / 'policy.json'
        path.write_text(json.dumps(dict(schema_version=1, frozen=True, validation_evidence=['dev.json'],
                                       global_asr=candidate(model='medium'), dialect_conditioning=dict(validated=False),
                                       english=dict(type='text_mt', name='opusmt', model_id=TRANSLATION_MODELS['opusmt'], revision='a'*40))))
        joblib.dump(self.artifact, self.model)
        with patch.object(module, 'ASRAdapter', side_effect=AssertionError('Torch fallback forbidden')), \
             patch.object(module, 'TranslationAdapter', side_effect=self.translator), \
             patch.object(module, 'build_features', side_effect=self.features), \
             patch('ptdialect.native_adapters.create_native_adapter', side_effect=lambda spec: self.speech(spec['model'])):
            result = module.run(self.audio, self.model, self.root / 'native-policy.json', pipeline_policy=path)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['asr']['name'], 'medium')
        self.assertEqual(result['conditioning']['status'], 'development-selected-native-policy')
        self.assertLess(self.events.index(('speech_close',)), self.events.index(('translation_open',)))

    def test_temperature_abstention_keeps_generic_asr(self):
        self.artifact.update(temperature={'T': 2}, abstention_threshold={'threshold': .8})
        result = self.infer('abstain.json')
        self.assertEqual(result['status'], 'completed')
        self.assertIsNone(result['detection']['label'])
        self.assertEqual(result['conditioning']['status'], 'generic_after_abstention')
        self.assertEqual(result['detection']['calibration']['status'], 'stored_temperature_applied')

    def test_selected_batch_mt_covers_all_chunks_and_closes_after_incomplete_output(self):
        from test_pipeline_policy import candidate
        policy=dict(global_asr=candidate(),dialect_conditioning={'validated':False},
                    english={'type':'mlx_text_mt'},_verified_development_runs=['synthetic-dev'])
        path=self.root/'mock-policy.json';path.write_text('{}')
        owner=self
        for count in (3,2):
            def factory(spec):
                owner.assertIsNone(owner.active,'MT started before speech exited')
                owner.active='translation';owner.events.append(('batch_mt_open',))
                class Adapter:
                    identity={'backend':'MOCK:isolated-MT'}
                    def translate_batch(self,texts):
                        owner.assertEqual(texts,['mock Portuguese hypothesis']*3)
                        return {'translations':[f'English {i}' for i in range(count)],'metadata':{'synthetic':True}}
                    def close(self):
                        owner.active=None;owner.events.append(('batch_mt_close',))
                return Adapter()
            with patch('ptdialect.pipeline_policy.load_policy',return_value=policy), \
                 patch('ptdialect.selected_runtime.create_speech_adapter',side_effect=lambda spec:self.speech(spec['model'])), \
                 patch('ptdialect.selected_runtime.create_selected_mt',side_effect=factory):
                result=self.infer(f'batch-{count}.json',pipeline_policy=path)
            self.assertIsNone(self.active)
            self.assertEqual(self.events[-1],('batch_mt_close',))
            if count==3:
                self.assertEqual(result['status'],'completed')
                self.assertEqual([c['english'] for c in result['chunks']],['English 0','English 1','English 2'])
                self.assertTrue(all(c['translation_seconds'] is None for c in result['chunks']))
            else:
                self.assertEqual(result['status'],'failed')
                self.assertIn('output count',result['error'])

    def test_more_than_fifty_chunk_texts_use_bounded_ordered_mt_batches(self):
        from test_pipeline_policy import candidate
        policy=dict(global_asr=candidate(),dialect_conditioning={'validated':False},
                    english={'type':'mlx_text_mt'},_verified_development_runs=['synthetic-dev'])
        path=self.root/'mock-long-policy.json';path.write_text('{}')
        sizes=[];owner=self
        class Adapter:
            identity={'backend':'MOCK:isolated-MT'}
            translated=0
            closed=False
            def translate_batch(self,texts):
                owner.assertLessEqual(len(texts),50)
                owner.assertEqual(texts,['mock Portuguese hypothesis']*len(texts));sizes.append(len(texts))
                result=[f'English {self.translated+i}' for i in range(len(texts))]
                self.translated+=len(texts)
                return {'translations':result,'metadata':{'synthetic':True}}
            def close(self):self.closed=True
        mt=Adapter();original_chunks=module.iter_audio_chunks
        # Shorter synthetic chunk schedule exercises65 texts with real65s audio
        # without creating a26-minute source file or running a neural decoder.
        with patch('ptdialect.pipeline_policy.load_policy',return_value=policy), \
             patch('ptdialect.selected_runtime.create_speech_adapter',side_effect=lambda spec:self.speech(spec['model'])), \
             patch('ptdialect.selected_runtime.create_selected_mt',return_value=mt), \
             patch.object(module,'iter_audio_chunks',side_effect=lambda audio,*args:original_chunks(audio,1)):
            result=self.infer('long-batches.json',pipeline_policy=path)
        self.assertEqual(result['status'],'completed');self.assertEqual(sizes,[50,15]);self.assertTrue(mt.closed)
        self.assertEqual([c['english'] for c in result['chunks']],[f'English {i}' for i in range(65)])
        self.assertEqual(result['audio_duration'],65)

    def test_training_hypothesis_checkpoint_ignores_final_asr_override(self):
        revision = 'a' * 40
        model_id = module.ASR_MODELS['whisper-turbo']
        self.artifact.update(feature='text_char', feature_revisions={model_id: revision},
                             hypothesis_policy={'asr_text': dict(model_id=model_id, revision=revision,
                                                                 asr_name='whisper-turbo')})
        result = self.infer('text.json', asr_name='whisper-medium')
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(self.events[:3], [('speech_open', 'whisper-turbo', revision),
                                          ('decode', 80000, None), ('speech_close',)])
        self.assertEqual(self.events[3], ('speech_open', 'whisper-medium', None))
        self.assertIn('asr_text', self.seen_features[0][1])

    def test_pin_guards_and_restoration(self):
        self.artifact.pop('feature_revisions')
        rejected = self.infer('reject.json')
        self.assertEqual(rejected['status'], 'failed')
        self.assertIn('Unversioned', rejected['error'])
        allowed = self.infer('allow.json', allow_unpinned=True)
        self.assertEqual(allowed['status'], 'completed')
        self.assertTrue(allowed['warnings'])
        revision = 'a' * 40
        model_id = module.features.MODELS['xlsr']
        self.artifact.update(feature='xlsr', feature_revisions={model_id: revision})
        old = {'another/model': 'b' * 40}
        with patch.object(module.features, 'MODEL_REVISIONS', old, create=True):
            result = self.infer('pinned.json')
            self.assertEqual(result['status'], 'completed')
            self.assertIs(module.features.MODEL_REVISIONS, old)
        self.assertEqual(self.seen_features[-1][2], {model_id: revision})
        self.artifact['feature_revisions'] = {model_id: 'main'}
        rejected = self.infer('mutable.json')
        self.assertEqual(rejected['status'], 'failed')
        self.assertIn('immutable', rejected['error'])

    def test_failed_checkpoint_and_overwrite_guard(self):
        self.artifact['temperature'] = {'T': -1}
        failed = self.infer('failed.json')
        self.assertEqual(failed['status'], 'failed')
        stored = json.loads((self.root / 'failed.json').read_text())
        self.assertEqual(stored['status'], 'failed')
        with self.assertRaises(FileExistsError):
            self.infer('failed.json')

    def test_medium_override_applies_before_pins_and_restores_on_width_failure(self):
        original_model = module.features.MODELS['whisper']
        original_width = module.features.FEATURE_BLOCKS['whisper']
        medium = 'openai/whisper-medium'
        self.artifact.update(feature='whisper', feature_model_overrides={'whisper': medium},
                             feature_revisions={medium: 'a' * 40}, feature_width=2048)
        def medium_features(records, name, cache):
            self.assertEqual(module.features.MODELS['whisper'], medium)
            self.assertEqual(module.features.FEATURE_BLOCKS['whisper'], (2048,))
            self.assertEqual(module.features.MODEL_REVISIONS, {medium: 'a' * 40})
            return np.zeros((1, 2048)), [records[0]['id']]
        with patch.object(self, 'features', side_effect=medium_features):
            result = self.infer('medium.json')
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['pinning']['feature_model_overrides'], {'whisper': medium})
        self.assertEqual(module.features.MODELS['whisper'], original_model)
        self.assertEqual(module.features.FEATURE_BLOCKS['whisper'], original_width)
        failed = self.infer('medium-bad-width.json')
        self.assertEqual(failed['status'], 'failed')
        self.assertIn('feature width', failed['error'])
        self.assertEqual(module.features.MODELS['whisper'], original_model)
        self.assertEqual(module.features.FEATURE_BLOCKS['whisper'], original_width)

    def test_qwen_runtime_provenance_uses_isolated_versions(self):
        from ptdialect.mlx_features import MODEL_ID, PIN
        current=dict(versions={'isolated-runtime': 'fixture'}, implementation_sha256='f'*64,
                     runtime_source_tree_sha256='e'*64,waveform_versions={'core': 'fixture'},device='mlx-metal')
        self.artifact.update(feature='qwen_encoder',feature_revisions={MODEL_ID:PIN},
                             feature_versions=current['versions'],feature_implementation_sha256=current['implementation_sha256'])
        with patch('ptdialect.mlx_features.identity',return_value=current) as identify:
            result=self.infer('qwen-runtime.json')
        self.assertEqual(result['status'],'completed')
        identify.assert_called_once_with(5,{MODEL_ID:PIN})
        self.assertEqual(result['feature_runtime']['versions'],current['versions'])
        self.assertFalse(any('Feature package versions differ' in warning for warning in result['warnings']))


    def test_four_encoder_all_component_runtime_proof_and_prediction(self):
        import copy
        from ptdialect import extended_features as route
        from ptdialect.mlx_features import PIN
        components=[dict(feature=name,model_id=route.MODEL_IDS[name],revision=PIN if name=='qwen_encoder' else 'a'*40,
                         versions={'fixture':name},implementation_sha256='f'*64,max_seconds=5)
                    for name in route.COMPONENTS]
        pins={item['model_id']:item['revision'] for item in components}
        self.artifact.update(feature=route.NAME,feature_revisions=pins,feature_width=7168,
                             feature_routing=route.routing_provenance(route.NAME),feature_identities=copy.deepcopy(components))
        def four_features(records,name,cache):
            self.assertEqual(module.features.MODEL_REVISIONS,pins)
            return np.zeros((1,7168)),[records[0]['id']]
        with patch('ptdialect.extended_features.runtime_provenance',return_value=components), \
             patch.object(self,'features',side_effect=four_features):
            result=self.infer('four-valid.json')
        self.assertEqual(result['status'],'completed')
        self.assertEqual([r['feature'] for r in result['feature_runtime']['components']],list(route.COMPONENTS))
        self.artifact['feature_identities'][-1]['versions']={'changed':'runtime'}
        self.events.clear();self.seen_features.clear()
        with patch('ptdialect.extended_features.runtime_provenance',return_value=components):
            rejected=self.infer('four-changed-runtime.json')
        self.assertEqual(rejected['status'],'failed')
        self.assertIn('provenance differs',rejected['error'])
        self.assertFalse(self.events)
        self.assertFalse(self.seen_features)


if __name__ == '__main__':
    unittest.main()
