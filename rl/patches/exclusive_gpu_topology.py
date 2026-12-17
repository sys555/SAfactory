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
_original_create_placement_groups = None
_original_slime_validate_args = None
_placements: list[tuple[str, set[str]]] = []
_original_rollout_manager_actor_class = None


def _pin_rollout_manager_to_configured_node() -> None:
    """Keep sessionful llm_proxy ports on the stable Gateway/Buffer host."""
    global _original_rollout_manager_actor_class

    node_ip = str(os.environ.get("PPO_ROLLOUT_MANAGER_NODE_IP") or "").strip()
    if not node_ip or _original_rollout_manager_actor_class is not None:
        return

    import slime.ray.rollout as rollout_module

    original = rollout_module.RolloutManager
    _original_rollout_manager_actor_class = original

    class PinnedRolloutManager:
        @staticmethod
        def options(**options):
            import ray
            from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

            matches = [
                node
                for node in ray.nodes()
                if node.get("Alive", False)
                and node.get("NodeManagerAddress") == node_ip
            ]
            if len(matches) != 1:
                raise RuntimeError(
                    "PPO_ROLLOUT_MANAGER_NODE_IP must identify exactly one alive "
                    f"Ray node: ip={node_ip!r} matches={len(matches)}"
                )
            if options.get("scheduling_strategy") is not None:
                raise RuntimeError(
                    "RolloutManager already has a scheduling strategy; refusing "
                    "to replace it with PPO head-node affinity"
                )
            options["scheduling_strategy"] = NodeAffinitySchedulingStrategy(
                node_id=matches[0]["NodeID"], soft=False
            )
            logger.info("Pinning RolloutManager to node %s", node_ip)
            return original.options(**options)

    rollout_module.RolloutManager = PinnedRolloutManager


def _expected_placements() -> list[tuple[str, int]]:
    configured = str(os.environ.get("PPO_PLACEMENT_ROLES") or "").strip()
    if configured:
        result: list[tuple[str, int]] = []
        for item in configured.split(","):
            role, separator, count = item.strip().partition(":")
            if not separator or not role or not count.isdigit() or int(count) <= 0:
                raise RuntimeError(
                    "PPO_PLACEMENT_ROLES must be comma-separated role:gpu-count entries"
                )
            result.append((role, int(count)))
        if len({role for role, _count in result}) != len(result):
            raise RuntimeError("PPO_PLACEMENT_ROLES contains duplicate roles")
        return result

    actor_gpus = _required_int("ACTOR_NUM_NODES") * _required_int(
        "ACTOR_NUM_GPUS_PER_NODE"
    )
    critic_gpus = _required_int("CRITIC_NUM_NODES") * _required_int(
        "CRITIC_NUM_GPUS_PER_NODE"
    )
    rollout_gpus = _required_int("PPO_PHYSICAL_ROLLOUT_GPUS")
    expected_train_gpus = _required_int("PPO_PHYSICAL_TRAIN_GPUS")
    if actor_gpus + critic_gpus != expected_train_gpus:
        raise RuntimeError(
            "actor+critic placement GPUs do not match physical training GPUs: "
            f"actor={actor_gpus}, critic={critic_gpus}, "
            f"physical_train={expected_train_gpus}"
        )
    return [
        ("training-actor", actor_gpus),
        ("training-critic", critic_gpus),
        ("rollout", rollout_gpus),
    ]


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
    expected = _expected_placements()
    call_index = len(_placements)
    if call_index >= len(expected):
        raise RuntimeError(
            f"exclusive_gpu_topology expected exactly {len(expected)} placement groups "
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

    require_cluster_coverage = str(
        os.environ.get("PPO_TOPOLOGY_REQUIRE_CLUSTER_COVERAGE") or "true"
    ).strip().lower() in {"1", "true", "yes", "on"}
    if len(_placements) == len(expected) and require_cluster_coverage:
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


def _patched_create_placement_groups(args):
    """Keep PPO critic placement separate across Slime API versions.

    Some Slime versions return the actor placement for the critic, creating
    only actor and rollout groups. Enforcing counts on individual calls alone
    cannot detect that when critic and rollout both request eight GPUs.
    """
    if str(os.environ.get("PPO_PLACEMENT_ROLES") or "").strip():
        return _original_create_placement_groups(args)
    if not args.use_critic or any(
        getattr(args, name, False)
        for name in ("colocate", "rollout_external", "debug_train_only", "debug_rollout_only")
    ):
        raise RuntimeError("Exclusive PPO topology requires separate actor, critic and rollout nodes")
    requested = [
        ("actor", args.actor_num_nodes * args.actor_num_gpus_per_node),
        ("critic", args.critic_num_nodes * args.critic_num_gpus_per_node),
        ("rollout", args.rollout_num_gpus),
    ]
    if [count for _role, count in requested] != [count for _role, count in _expected_placements()]:
        raise RuntimeError(
            f"Slime GPU arguments {requested} do not match the exclusive PPO role configuration "
            f"{_expected_placements()}"
        )
    placements = {}
    try:
        for role, count in requested:
            placements[role] = _patched_create_placement_group(count)
    except BaseException:
        from ray.util.placement_group import remove_placement_group

        for pg, _indices, _ids in placements.values():
            remove_placement_group(pg)
        raise
    return placements


def _patched_slime_validate_args(args, *positional, **kwargs):
    result = _original_slime_validate_args(args, *positional, **kwargs)
    validated = result[0]
    if validated.use_critic and not str(os.environ.get("PPO_PLACEMENT_ROLES") or "").strip():
        # Newer Slime unconditionally resets critic topology to the actor's
        # topology during validation, ignoring the explicit critic CLI flags.
        validated.critic_num_nodes = _required_int("CRITIC_NUM_NODES")
        validated.critic_num_gpus_per_node = _required_int("CRITIC_NUM_GPUS_PER_NODE")
    return result


def apply_patch() -> None:
    global _original_create_placement_group, _original_create_placement_groups
    global _original_slime_validate_args
    from slime.ray import placement_group as slime_pg_module
    from slime.utils import arguments as slime_args_module

    _original_create_placement_group = slime_pg_module._create_placement_group
    _original_create_placement_groups = slime_pg_module.create_placement_groups
    slime_pg_module._create_placement_group = _patched_create_placement_group
    slime_pg_module.create_placement_groups = _patched_create_placement_groups
    _original_slime_validate_args = slime_args_module.slime_validate_args
    slime_args_module.slime_validate_args = _patched_slime_validate_args
    _pin_rollout_manager_to_configured_node()
    logger.info("Enabled fail-closed exclusive training/rollout GPU topology")


apply_patch()
