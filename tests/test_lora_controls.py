"""Tiny mocked encoder only; no pretrained weights or downloads."""
from types import SimpleNamespace
import copy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import weakref
import numpy as np
import torch
from torch import nn

from ptdialect.lora_study import AudioLoRADetector, LoRALinear, adapter_state, frozen_fingerprint, prepare_cohort
from ptdialect import lora_study
from ptdialect.methods import make_estimator


class Attention(nn.Module):
    def __init__(self):
        super().__init__(); self.q_proj = nn.Linear(4, 4); self.v_proj = nn.Linear(4, 4)
    def forward(self, x): return torch.tanh(self.q_proj(x) + self.v_proj(x))


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Module() for _ in range(3)])
        for layer in self.layers: layer.self_attn = Attention()
    def forward(self, input_features):
        x = input_features.transpose(1, 2)
        for layer in self.layers: x = layer.self_attn(x)
        return SimpleNamespace(last_hidden_state=x)


class LoRAControlTests(unittest.TestCase):
    def test_only_last_two_qv_adapters_and_head_update(self):
        torch.manual_seed(17)
        model = AudioLoRADetector(TinyEncoder(), 2, hidden_size=4)
        self.assertNotIsInstance(model.encoder.layers[0].self_attn.q_proj, LoRALinear)
        self.assertEqual(sum(isinstance(m, LoRALinear) for m in model.modules()), 4)
        before = frozen_fingerprint(model); initial = adapter_state(model)
        model.set_training(True)
        self.assertFalse(model.encoder.training)
        self.assertTrue(all(m.adapter_dropout.training for m in model.modules() if isinstance(m, LoRALinear)))
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01)
        for _ in range(2):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(torch.randn(1, 4, 6), [3]), torch.tensor([1]))
            loss.backward(); optimizer.step()
        self.assertEqual(frozen_fingerprint(model), before)
        state = adapter_state(model)
        self.assertTrue(any(not torch.equal(initial[k], value) for k, value in state.items() if k.endswith(".B")))
        self.assertTrue(any(not torch.equal(initial[k], value) for k, value in state.items() if k.startswith("head.")))
        self.assertTrue(all(k.startswith("head.") or k.endswith((".A", ".B")) for k in state))

    def test_speaker_overlap_is_rejected_before_training(self):
        rows = []
        for split in ("train", "dev"):
            rows.append(dict(id=split, split=split, label="a", speaker_id="shared", recording_id=split))
        with self.assertRaisesRegex(ValueError, "leakage"):
            prepare_cohort(rows, allow_exploratory=True)

    def test_factory_cannot_silently_use_frozen_linear_probe(self):
        with self.assertRaisesRegex(ValueError, "lora_study"):
            make_estimator("D35", 2)

    def test_adapter_roundtrip_inference_is_exact_and_disposes_model(self):
        torch.manual_seed(17)
        base = TinyEncoder(); frozen = copy.deepcopy(base.state_dict())
        model = AudioLoRADetector(base, 2, hidden_size=4)
        values = torch.randn(1, 4, 6)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01)
        model.set_training(True)
        for _ in range(2):
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(values, [3]), torch.tensor([1])).backward(); optimizer.step()
        model.set_training(False)
        with torch.inference_mode(): expected = model(values, [3]).softmax(-1).numpy()
        def loader():
            encoder = TinyEncoder(); encoder.load_state_dict(frozen)
            return encoder, object()
        with tempfile.TemporaryDirectory() as directory, patch.dict(lora_study.CONFIG, {"hidden_size": 4}), patch.object(lora_study, "_load_base_cached", side_effect=loader):
            path = Path(directory) / "adapter.pt"
            torch.save(lora_study.make_artifact_payload(model, ["a", "b"], "a" * 40, "b" * 64), path)
            loaded, _, labels = lora_study.load_trained_adapter(path)
            self.assertEqual(labels, ["a", "b"])
            self.assertFalse(loaded.encoder.training)
            with torch.inference_mode(): actual = loaded(values, [3]).softmax(-1).numpy()
            np.testing.assert_array_equal(expected, actual)
            refs = []; original = lora_study._model_from_payload
            def tracked(payload):
                output = original(payload); refs.append(weakref.ref(output[0])); return output
            class NoReferences(dict):
                def __getitem__(self, key):
                    if key not in {"id", "path"}: raise AssertionError("reference/label access")
                    return super().__getitem__(key)
            def input_stub(record, processor, return_seconds=False):
                self.assertEqual(set(record), {"id", "path"})
                self.assertTrue(torch.is_inference_mode_enabled())
                return values, [3], .06
            with patch.object(lora_study, "_model_from_payload", side_effect=tracked), patch.object(lora_study, "_input", side_effect=input_stub):
                probability, identity = lora_study.predict_audio_artifact(path, [NoReferences(id="one", path="unused")])
            np.testing.assert_array_equal(probability, expected)
            self.assertTrue(identity["inference_mode"])
            self.assertIsNone(refs[0]())

    def test_reload_refuses_missing_mismatched_keys_shapes_and_checksum(self):
        model = AudioLoRADetector(TinyEncoder(), 2, hidden_size=4)
        with tempfile.TemporaryDirectory() as directory, patch.dict(lora_study.CONFIG, {"hidden_size": 4}):
            path = Path(directory) / "bad.pt"
            clean = lora_study.make_artifact_payload(model, ["a", "b"], "a" * 40, "b" * 64)
            with patch.object(lora_study, "_load_base_cached", side_effect=AssertionError("must reject before loading")):
                for defect in ("missing", "shape", "checksum", "pin", "config"):
                    payload = copy.deepcopy(clean)
                    if defect == "missing": payload["trainable_state"].pop("head.bias")
                    if defect == "shape":
                        payload["trainable_state"]["head.weight"] = payload["trainable_state"]["head.weight"][:, :-1]
                        payload["state_sha256"] = lora_study._state_checksum(payload["trainable_state"])
                    if defect == "checksum": payload["state_sha256"] = "0" * 64
                    if defect == "pin": payload["base_revision"] = "wrong"
                    if defect == "config": payload["config"]["rank"] = 4
                    torch.save(payload, path)
                    with self.subTest(defect=defect), self.assertRaises(ValueError):
                        lora_study.load_trained_adapter(path)

    def test_atomic_private_checkpoint_preserves_history_best_and_optimizer_only(self):
        model = AudioLoRADetector(TinyEncoder(), 2, hidden_size=4)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01)
        result = dict(run_id="fixture", source_sha256=lora_study._source_hash(), code_commit="a" * 40, training_digest="b" * 64)
        history = [{"epoch": 1, "speaker_weighted_dev_loss": .5}]
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as directory, patch.dict(lora_study.CONFIG, {"hidden_size": 4}):
            try:
                os.chdir(directory)
                path = lora_study._checkpoint(model, optimizer, result, ["a", "b"], history, adapter_state(model), 1, 10, 80, "epoch_complete")
                payload = torch.load(path, weights_only=True, map_location="cpu")
                self.assertEqual(payload["completed_epochs"], 1)
                self.assertEqual(payload["optimizer_steps"], 10)
                self.assertEqual(payload["history"], history)
                self.assertIsNotNone(payload["best_adapter_sha256"])
                self.assertEqual(len(payload["adapter_payload"]["trainable_state"]), 10)
                self.assertEqual(len(payload["best_adapter_state"]), 10)
                self.assertFalse(list(Path(path).parent.glob("*.tmp")))
                self.assertFalse(payload["resume_implemented"])
            finally:
                os.chdir(previous)


if __name__ == "__main__": unittest.main()
