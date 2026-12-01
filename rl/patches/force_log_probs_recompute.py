"""Force Slime to recompute old log-probs before advantage calculation.

Slime v0.4.0 skips the standalone ``compute_log_prob`` forward when a rollout
contains exactly one training step and several other policy-loss conditions
hold. In that branch the policy-loss forward reuses its own detached
log-probs. SAfactory TMax intentionally wants a distinct old-policy forward,
matching the legacy Geo3K behavior.

This patch only disables ``can_reuse_log_probs_in_loss``. It leaves Slime's
native ``compute_log_prob`` implementation, advantages, policy loss, KL,
microbatch schedule, and model code unchanged. Source validation is strict so
an incompatible Slime release fails at startup instead of silently reverting
to log-prob reuse.
"""

from __future__ import annotations

import inspect
import logging
import textwrap


logger = logging.getLogger(__name__)

_REUSE_ASSIGNMENT = "can_reuse_log_probs_in_loss = ("
_FORCED_ASSIGNMENT = "can_reuse_log_probs_in_loss = False and ("


def _rewrite_train_actor_source(source: str) -> str:
    if _FORCED_ASSIGNMENT in source:
        return source
    count = source.count(_REUSE_ASSIGNMENT)
    if count != 1:
        raise RuntimeError(
            "expected exactly one can_reuse_log_probs_in_loss assignment in "
            f"Slime train_actor, found {count}"
        )
    return source.replace(_REUSE_ASSIGNMENT, _FORCED_ASSIGNMENT, 1)


def apply_patch() -> None:
    from slime.backends.megatron_utils import actor as actor_module

    actor_class = actor_module.MegatronTrainRayActor
    original = actor_class.train_actor
    source = textwrap.dedent(inspect.getsource(original))
    patched_source = _rewrite_train_actor_source(source)

    namespace: dict[str, object] = {}
    exec(
        compile(patched_source, actor_module.__file__, "exec"),
        actor_module.__dict__,
        namespace,
    )
    patched = namespace["train_actor"]
    patched.__module__ = original.__module__
    patched.__name__ = original.__name__
    patched.__qualname__ = original.__qualname__
    patched.__doc__ = original.__doc__
    actor_class.train_actor = patched
    logger.info(
        "Disabled can_reuse_log_probs_in_loss; old log-probs will be "
        "recomputed by the Megatron actor"
    )


apply_patch()
