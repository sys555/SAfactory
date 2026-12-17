import pytest

torch = pytest.importorskip("torch")

from rl.convert_patcheval_critic_qg8 import convert_fused_qkv_groups, target_name
from rl.convert_qwen35_27b_qg8_hf import duplicate_heads


@pytest.mark.parametrize("empty_te_state", [None, torch.empty(0, dtype=torch.uint8)])
def test_native_checkpoint_round_trip_and_tp_resharding(tmp_path, empty_te_state):
    # Integration regression: a nested vanilla DCP checkpoint does not use
    # Megatron storage keys or encode TE ShardedObjects correctly.
    pytest.importorskip("megatron.core")
    from megatron.core import dist_checkpointing
    from megatron.core.dist_checkpointing.mapping import ShardedObject, ShardedTensor
    from megatron.core.dist_checkpointing.strategies.torch import TorchDistLoadShardedStrategy
    from rl.convert_patcheval_critic_qg8 import (
        checkpoint_process_group, native_model_state, reference_schema, verify_native_checkpoint,
        save_native_checkpoint,
    )
    from torch.distributed.checkpoint import FileSystemReader

    weights = {
        "embedding.word_embeddings.weight": torch.arange(48, dtype=torch.float32).reshape(8, 6),
        "decoder.layers.0.mlp.linear_fc1.weight": torch.arange(96, dtype=torch.float32).reshape(16, 6),
        "output_layer.weight": torch.arange(6, dtype=torch.float32).reshape(1, 6),
        "output_layer.bias": torch.tensor([0.125]),
    }
    extra_key = "decoder.layers.0.mlp.linear_fc1._extra_state"
    reference = tmp_path / "reference"
    converted = tmp_path / "converted"
    reference.mkdir()
    converted.mkdir()
    with checkpoint_process_group():
        save_native_checkpoint({"model": {
            **{key: ShardedTensor.from_rank_offsets(key, value) for key, value in weights.items()
               if key != "output_layer.bias"},
            extra_key: ShardedObject(extra_key, empty_te_state, (1,), (0,)),
        }, "rng_state": ShardedObject("rng_state", {"seed": 123}, (1,), (0,)),
            "optimizer": {"moment": ShardedTensor.from_rank_offsets("optimizer.moment", torch.ones(6))},
        }, str(reference))
        tensors, objects = reference_schema(reference)
        assert set(tensors) == set(weights) - {"output_layer.bias"}
        save_native_checkpoint(native_model_state(weights, tensors, objects), converted)
        verification = verify_native_checkpoint(converted, weights)
        assert verification == dict(backend="megatron-native", tensor_count=4,
                                    extra_state_count=1, all_tensors_equal=True)
        keys = FileSystemReader(str(converted)).read_metadata().state_dict_metadata
        assert set(weights) <= set(keys)
        assert not any(key.startswith("model.") for key in keys)
        # Simulate all four TP ranks reading their slices from a full tensor.
        key = "decoder.layers.0.mlp.linear_fc1.weight"
        for rank in range(4):
            shard = ShardedTensor.from_rank_offsets(
                key, torch.empty(4, 6), (0, rank, 4),
            )
            loaded = TorchDistLoadShardedStrategy().load({"local_fc1": shard}, converted)
            torch.testing.assert_close(loaded["local_fc1"], weights[key][rank * 4:(rank + 1) * 4])


def _unpack_fused(tensor, groups, heads, head_dim):
    q_per_group = heads // groups
    grouped = tensor.reshape(groups, 2 * q_per_group + 2, head_dim, -1)
    query = grouped[:, : 2 * q_per_group].reshape(groups, 2, q_per_group, head_dim, -1)
    query = query.transpose(1, 2).reshape(heads, 2, head_dim, -1)
    key = grouped[:, 2 * q_per_group].reshape(groups, head_dim, -1)
    value = grouped[:, 2 * q_per_group + 1].reshape(groups, head_dim, -1)
    return query, key, value


def test_duplicate_heads_repeats_each_kv_head_contiguously():
    source = torch.arange(4 * 2 * 3).reshape(8, 3)
    actual = duplicate_heads(source, old_heads=4, new_heads=8).reshape(8, 2, 3)
    expected = source.reshape(4, 2, 3).repeat_interleave(2, dim=0)
    torch.testing.assert_close(actual, expected)


def test_fused_qkv_regroup_preserves_query_to_kv_assignment():
    heads, old_groups, new_groups, head_dim, hidden = 24, 4, 8, 2, 3
    rows = old_groups * (2 * (heads // old_groups) + 2) * head_dim
    source = torch.arange(rows * hidden).reshape(rows, hidden)
    converted = convert_fused_qkv_groups(
        source,
        num_attention_heads=heads,
        source_query_groups=old_groups,
        target_query_groups=new_groups,
        head_dim=head_dim,
    )
    old_q, old_k, old_v = _unpack_fused(source, old_groups, heads, head_dim)
    new_q, new_k, new_v = _unpack_fused(converted, new_groups, heads, head_dim)
    torch.testing.assert_close(new_q, old_q)
    torch.testing.assert_close(new_k, old_k.repeat_interleave(2, dim=0))
    torch.testing.assert_close(new_v, old_v.repeat_interleave(2, dim=0))
    for head in range(heads):
        torch.testing.assert_close(new_k[head // 3], old_k[head // 6])
        torch.testing.assert_close(new_v[head // 3], old_v[head // 6])


def test_qg4_format_conversion_preserves_qkv_bit_for_bit():
    source = torch.arange(4 * (2 * 6 + 2) * 2 * 3).reshape(-1, 3)
    converted = convert_fused_qkv_groups(
        source, num_attention_heads=24, source_query_groups=4,
        target_query_groups=4, head_dim=2,
    )
    assert torch.equal(converted, source)


def test_external_critic_linear_attention_norm_maps_to_current_model_key():
    assert target_name(
        "decoder.layers.3.self_attention.in_proj.layer_norm_weight"
    ) == "decoder.layers.3.self_attention.input_layernorm.weight"
