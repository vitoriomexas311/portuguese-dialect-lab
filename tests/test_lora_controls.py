"""Tiny mocked encoder only; no pretrained weights or downloads."""
from types import SimpleNamespace
import unittest
import torch
from torch import nn

from ptdialect.lora_study import AudioLoRADetector, LoRALinear, adapter_state, frozen_fingerprint, prepare_cohort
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


if __name__ == "__main__": unittest.main()
