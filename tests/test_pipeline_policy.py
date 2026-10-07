import json
import tempfile
import unittest
from pathlib import Path
from ptdialect.pipeline_policy import load_policy, select_asr
from ptdialect.downstream import TRANSLATION_MODELS


def candidate(backend='whisper.cpp', model='medium', task='transcribe'):
    return dict(backend=backend, model=model, device='metal', task=task,
                pins=dict(model_id='test-repo', revision='a'*40, sha256='b'*64, source_revision='c'*40))


class PolicyControls(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)
        self.evidence = self.root / 'dev.json'
        self.evidence.write_text(json.dumps(dict(status='completed', split='dev', run_id='controlled-dev',
                                                 human_english_provenance_enabled=True,
                                                 translation_metrics={'chrf_plus_plus': 10})))
        self.path = self.root / 'policy.json'
        self.policy = dict(schema_version=1, frozen=True, validation_evidence=['dev.json'],
                           global_asr=candidate(), dialect_conditioning=dict(validated=False),
                           english=dict(type='text_mt', name='opusmt', model_id=TRANSLATION_MODELS['opusmt'], revision='d'*40))

    def tearDown(self):
        self.tmp.cleanup()

    def load(self):
        self.path.write_text(json.dumps(self.policy)); return load_policy(self.path)

    def test_sealed_test_scores_cannot_select_a_policy(self):
        self.evidence.write_text(json.dumps(dict(status='completed', split='test')))
        with self.assertRaises(ValueError): self.load()

    def test_unknown_uses_selected_global_not_an_unvalidated_route(self):
        self.policy['dialect_conditioning'] = dict(validated=True, validation_evidence=['dev.json'],
                                                  routes={'PT': candidate('nemo', 'parakeet')})
        loaded = self.load(); spec, prompt, metadata = select_asr(loaded, None)
        self.assertEqual(spec, self.policy['global_asr']); self.assertIsNone(prompt)
        self.assertTrue(metadata['unknown_fallback']); self.assertFalse(metadata['conditioning_validated'])
        spec, _, metadata = select_asr(loaded, 'PT')
        self.assertEqual(spec['backend'], 'nemo'); self.assertTrue(metadata['conditioning_validated'])

    def test_unvalidated_conditioning_does_not_activate_a_route(self):
        self.policy['dialect_conditioning'] = dict(validated=False, routes={'PT': candidate('nemo', 'parakeet')})
        spec, _, metadata = select_asr(self.load(), 'PT')
        self.assertEqual(spec['model'], 'medium'); self.assertFalse(metadata['conditioning_validated'])

    def test_unsupported_parakeet_prompt_is_rejected_before_inference(self):
        self.policy['dialect_conditioning'] = dict(validated=True, validation_evidence=['dev.json'],
                                                  routes={'PT': candidate('nemo', 'parakeet')}, prompts={'PT': 'documented prompt'})
        with self.assertRaises(ValueError): self.load()

    def test_missing_weight_pin_is_rejected(self):
        del self.policy['global_asr']['pins']['sha256']
        with self.assertRaises(ValueError): self.load()

    def test_english_model_cannot_be_selected_without_reference_scoring(self):
        self.evidence.write_text(json.dumps(dict(status='completed', split='dev', run_id='controlled-dev')))
        with self.assertRaises(ValueError): self.load()

    def test_direct_translation_requires_a_translation_trained_model(self):
        self.policy['english'] = dict(type='direct_speech', candidate=candidate(model='large-v3-turbo', task='translate'))
        with self.assertRaises(ValueError): self.load()

    def test_experimental_mlx_candidates_have_typed_source_hashes_and_no_dialect_prompt(self):
        from ptdialect.selected_runtime import asr_pins,mt_pins,MT_MODEL
        asr_identity=dict(model_id='Qwen/Qwen3-ASR-0.6B',model_revision='a'*40,
                          weight_sha256='b'*64,source_tree_sha256='c'*64)
        self.policy['global_asr']=dict(backend='mlx-qwen3-asr',model='qwen3-asr-0.6b',task='transcribe',device='mlx-metal',pins=asr_pins(asr_identity))
        self.policy['english']=dict(type='mlx_text_mt',model_id=MT_MODEL,
            pins=mt_pins(dict(model=dict(repository=MT_MODEL,revision='d'*40,files=[]),system_prompt='fixed')))
        self.assertEqual(self.load()['global_asr']['backend'],'mlx-qwen3-asr')
        self.policy['dialect_conditioning']=dict(validated=True,validation_evidence=['dev.json'],prompts={'PT':'unsupported hint'})
        with self.assertRaisesRegex(ValueError,'prompt mechanism'):self.load()


if __name__ == '__main__': unittest.main()
