"""Verify the compatibility hook never shares actor/critic GPU placements."""
import ast
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture
def hook(monkeypatch):
    # Load only this compatibility function; importing the module applies live
    # Slime patches and requires the GPU image's packages.
    source = Path(__file__).resolve().parents[2] / 'rl/patches/exclusive_gpu_topology.py'
    tree = ast.parse(source.read_text())
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in ('_patched_create_placement_groups', '_patched_slime_validate_args')]
    import os
    monkeypatch.delenv('PPO_PLACEMENT_ROLES', raising=False)
    calls, removed = [], []
    def allocate(count):
        calls.append(count)
        return (f'pg-{len(calls)}', list(range(count)), list(range(count)))
    namespace = dict(os=os, _patched_create_placement_group=allocate,
                     _expected_placements=lambda: [('actor', 16), ('critic', 8), ('rollout', 8)])
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), namespace)
    module = ModuleType('ray.util.placement_group')
    module.remove_placement_group = removed.append
    monkeypatch.setitem(sys.modules, 'ray.util.placement_group', module)
    args = SimpleNamespace(use_critic=True, actor_num_nodes=2, actor_num_gpus_per_node=8,
                           critic_num_nodes=1, critic_num_gpus_per_node=8, rollout_num_gpus=8)
    return namespace, args, calls, removed


def test_critic_has_its_own_whole_node(hook):
    namespace, args, calls, _ = hook
    placements = namespace['_patched_create_placement_groups'](args)
    assert calls == [16, 8, 8]
    assert len({pg[0] for pg in placements.values()}) == 3


def test_equal_actor_critic_with_two_rollout_nodes(hook):
    namespace, args, calls, _ = hook
    args.actor_num_nodes = 1
    args.rollout_num_gpus = 16
    namespace['_expected_placements'] = lambda: [('actor', 8), ('critic', 8), ('rollout', 16)]
    placements = namespace['_patched_create_placement_groups'](args)
    assert calls == [8, 8, 16]
    assert len({pg[0] for pg in placements.values()}) == 3


def test_partial_allocations_are_released(hook):
    namespace, args, calls, removed = hook
    allocate = namespace['_patched_create_placement_group']
    def fail_last(count):
        if len(calls) == 2:
            raise RuntimeError('rollout allocation failed')
        return allocate(count)
    namespace['_patched_create_placement_group'] = fail_last
    with pytest.raises(RuntimeError, match='rollout allocation failed'):
        namespace['_patched_create_placement_groups'](args)
    assert removed == ['pg-1', 'pg-2']


def test_other_role_recipes_keep_their_original_allocator(hook, monkeypatch):
    namespace, args, calls, _ = hook
    monkeypatch.setenv('PPO_PLACEMENT_ROLES', 'policy-train:8,policy-rollout:8')
    namespace['_original_create_placement_groups'] = lambda args: 'custom'
    assert namespace['_patched_create_placement_groups'](args) == 'custom'
    assert calls == []


def test_mismatched_role_counts_fail_before_allocating(hook):
    namespace, args, calls, _ = hook
    args.critic_num_gpus_per_node = 4
    with pytest.raises(RuntimeError, match='do not match'):
        namespace['_patched_create_placement_groups'](args)
    assert calls == []


def test_validator_cannot_replace_explicit_critic_topology_with_actor(hook):
    namespace, args, _, _ = hook
    restore_plan = object()
    def upstream_validator(args):
        args.critic_num_nodes = args.actor_num_nodes
        args.critic_num_gpus_per_node = args.actor_num_gpus_per_node
        return args, restore_plan
    namespace['_original_slime_validate_args'] = upstream_validator
    namespace['_required_int'] = {'CRITIC_NUM_NODES': 1, 'CRITIC_NUM_GPUS_PER_NODE': 8}.__getitem__
    validated, plan = namespace['_patched_slime_validate_args'](args)
    assert validated.critic_num_nodes == 1
    assert validated.critic_num_gpus_per_node == 8
    assert plan is restore_plan
