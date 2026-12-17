"""CPU contracts for the H200 Qwen norm adapter."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from qwen35_h200_spec import SequenceParallelRMSNorm, patch_norms


TO_HF_PATH = (
    Path(__file__).resolve().parents[4]
    / "slime/slime/backends/megatron_utils/megatron_to_hf/qwen3_5.py"
)
TO_HF_SPEC = importlib.util.spec_from_file_location("coding_agent_qwen35_to_hf", TO_HF_PATH)
TO_HF = importlib.util.module_from_spec(TO_HF_SPEC)
TO_HF_SPEC.loader.exec_module(TO_HF)


class Identity:
    pass


class QwenH200SpecTests(unittest.TestCase):
    def test_rmsnorm_preserves_zero_centered_checkpoint_contract(self):
        config = SimpleNamespace(layernorm_zero_centered_gamma=True, sequence_parallel=True)
        norm = SequenceParallelRMSNorm(config, 4, eps=1e-6)
        self.assertEqual(list(norm.state_dict()), ["weight"])
        self.assertTrue(norm.weight.sequence_parallel)
        norm.load_state_dict({"weight": torch.tensor([0.1, -0.2, 0.3, 0.4])})
        value = torch.randn(2, 4, requires_grad=True)
        expected = torch.nn.functional.rms_norm(value, (4,), norm.weight + 1, 1e-6)
        torch.testing.assert_close(norm(value), expected)

    def test_patch_replaces_norms_but_preserves_identity_and_mlp(self):
        attention = SimpleNamespace(q_layernorm=object(), k_layernorm=Identity)
        mlp = object()
        submodules = SimpleNamespace(
            input_layernorm=Identity,
            pre_mlp_layernorm=object(),
            sharded_state_dict_keys_map={"pre_mlp_layernorm.": "old", "other": "keep"},
            self_attention=SimpleNamespace(submodules=attention),
            mlp=mlp,
        )
        spec = SimpleNamespace(layer_norm=object(), layer_specs=[SimpleNamespace(submodules=submodules)])
        self.assertIs(patch_norms(spec, Identity), spec)
        self.assertIs(spec.layer_norm, SequenceParallelRMSNorm)
        self.assertIs(submodules.input_layernorm, Identity)
        self.assertIs(submodules.pre_mlp_layernorm, SequenceParallelRMSNorm)
        self.assertIs(attention.q_layernorm, SequenceParallelRMSNorm)
        self.assertIs(attention.k_layernorm, Identity)
        self.assertIs(submodules.mlp, mlp)
        self.assertEqual(submodules.sharded_state_dict_keys_map, {"other": "keep"})

    def test_standalone_norms_convert_to_huggingface_names(self):
        args = SimpleNamespace(
            kv_channels=256,
            hidden_size=2048,
            num_attention_heads=16,
            num_query_groups=2,
        )
        weight = torch.ones(2048)
        mappings = {
            "input_layernorm.weight": "input_layernorm.weight",
            "pre_mlp_layernorm.weight": "post_attention_layernorm.weight",
            "self_attention.q_layernorm.weight": "self_attn.q_norm.weight",
            "self_attention.k_layernorm.weight": "self_attn.k_norm.weight",
        }
        for source, target in mappings.items():
            with self.subTest(source=source):
                converted = TO_HF.convert_qwen3_5_to_hf(
                    args,
                    f"module.module.decoder.layers.11.{source}",
                    weight,
                )
                self.assertEqual([name for name, _ in converted], [f"model.language_model.layers.11.{target}"])
                self.assertIs(converted[0][1], weight)


if __name__ == "__main__":
    unittest.main()
