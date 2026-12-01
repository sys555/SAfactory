import pytest

torch = pytest.importorskip("torch")

from rl.convert_patcheval_critic_qg8 import convert_fused_qkv_groups
from rl.convert_qwen35_27b_qg8_hf import duplicate_heads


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
