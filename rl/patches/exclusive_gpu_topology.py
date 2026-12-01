"""Enforce node-exclusive actor, critic, and rollout placement groups.

The coding PPO RJobs allocate whole 8-GPU nodes. The Slime image used by the
campaign creates separate placement groups for actor, critic, and rollout.
This patch keeps Slime's PACK placement, then fails closed unless every group
uses whole nodes, training groups are disjoint from rollout, and all groups
together cover every GPU node in the Ray cluster.
"""

from __future__ import annotations

from collections import Counter
import logging
import os


logger = logging.getLogger(__name__)

_original_create_placement_group = None
_placements: list[tuple[str, set[str]]] = []


def _required_int(name: str) -> int:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} is required by exclusive_gpu_topology")
    parsed = int(value)
    if parsed <= 0:
        raise RuntimeError(f"{name} must be positive, got {value!r}")
    return parsed


def _gpu_node_ips(ray) -> set[str]:
    nodes = set()
    for node in ray.nodes():
        if not node.get("Alive", False):
            continue
        if float(node.get("Resources", {}).get("GPU", 0)) <= 0:
            continue
        nodes.add(node["NodeManagerAddress"])
    return nodes


def _inspect_bundle_nodes(ray, pg, bundle_indices: list[int]) -> list[str]:
    from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
    from slime.ray.placement_group import InfoActor

    actors = [
        InfoActor.options(
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=pg,
                placement_group_bundle_index=bundle_index,
            )
        ).remote()
        for bundle_index in bundle_indices
    ]
    try:
        return [node_ip for node_ip, _gpu_id in ray.get(
            [actor.get_ip_and_gpu_id.remote() for actor in actors]
        )]
    finally:
        for actor in actors:
            ray.kill(actor)


def _patched_create_placement_group(num_gpus):
    import ray

    gpus_per_node = _required_int("PPO_GPUS_PER_NODE")
    actor_gpus = _required_int("ACTOR_NUM_NODES") * _required_int("ACTOR_NUM_GPUS_PER_NODE")
    critic_gpus = _required_int("CRITIC_NUM_NODES") * _required_int("CRITIC_NUM_GPUS_PER_NODE")
    rollout_gpus = _required_int("PPO_PHYSICAL_ROLLOUT_GPUS")
    expected_train_gpus = _required_int("PPO_PHYSICAL_TRAIN_GPUS")
    if actor_gpus + critic_gpus != expected_train_gpus:
        raise RuntimeError(
            "actor+critic placement GPUs do not match physical training GPUs: "
            f"actor={actor_gpus}, critic={critic_gpus}, "
            f"physical_train={expected_train_gpus}"
        )
    expected = [
        ("training-actor", actor_gpus),
        ("training-critic", critic_gpus),
        ("rollout", rollout_gpus),
    ]
    call_index = len(_placements)
    if call_index >= len(expected):
        raise RuntimeError(
            "exclusive_gpu_topology expected exactly three placement groups "
            f"but Slime requested an additional {num_gpus}-GPU group"
        )

    role, expected_gpus = expected[call_index]
    if num_gpus != expected_gpus:
        raise RuntimeError(
            f"{role} placement requested {num_gpus} GPUs; expected {expected_gpus}"
        )
    if num_gpus % gpus_per_node:
        raise RuntimeError(
            f"{role} placement size {num_gpus} is not a multiple of "
            f"{gpus_per_node} GPUs per node"
        )

    result = _original_create_placement_group(num_gpus)
    pg, reordered_bundle_indices, _reordered_gpu_ids = result
    node_ips = _inspect_bundle_nodes(ray, pg, reordered_bundle_indices)
    node_counts = Counter(node_ips)
    partial_nodes = {
        node_ip: count
        for node_ip, count in node_counts.items()
        if count != gpus_per_node
    }
    if partial_nodes:
        raise RuntimeError(
            f"{role} placement mixed or partially occupied nodes: {partial_nodes}; "
            f"each node must contain exactly {gpus_per_node} {role} GPUs"
        )

    role_nodes = set(node_counts)
    for previous_role, previous_nodes in _placements:
        overlap = role_nodes & previous_nodes
        if overlap:
            raise RuntimeError(
                f"GPU nodes cannot mix roles: {sorted(overlap)} are both "
                f"{previous_role} and {role}"
            )
    _placements.append((role, role_nodes))
    logger.info("Exclusive GPU topology: %s nodes=%s", role, sorted(role_nodes))

    if len(_placements) == len(expected):
        expected_node_count = _required_int("PPO_GPU_NODE_COUNT")
        assigned_nodes = set().union(*(nodes for _role, nodes in _placements))
        cluster_nodes = _gpu_node_ips(ray)
        if len(cluster_nodes) != expected_node_count:
            raise RuntimeError(
                f"Ray has {len(cluster_nodes)} GPU nodes, expected "
                f"{expected_node_count}: {sorted(cluster_nodes)}"
            )
        if assigned_nodes != cluster_nodes:
            raise RuntimeError(
                "Every GPU node must be exclusively training or rollout; "
                f"unassigned={sorted(cluster_nodes - assigned_nodes)}, "
                f"unknown={sorted(assigned_nodes - cluster_nodes)}"
            )
        logger.info(
            "Exclusive GPU topology verified: all %d nodes assigned exactly one role",
            expected_node_count,
        )

    return result


def apply_patch() -> None:
    global _original_create_placement_group
    from slime.ray import placement_group as slime_pg_module

    _original_create_placement_group = slime_pg_module._create_placement_group
    slime_pg_module._create_placement_group = _patched_create_placement_group
    logger.info("Enabled fail-closed exclusive training/rollout GPU topology")


apply_patch()
