"""Run the image's native train loop with a fixed checkpoint cadence."""

import ast
import inspect
import os
from pathlib import Path
import sys


DATA_MOUNT = Path(
    os.environ.get("PPO_DATA_MOUNT", "/mnt/shared-storage-user/evobox-share")
)
OUTPUT_ROOT = Path(
    os.environ.get("PPO_OUTPUT_ROOT", str(DATA_MOUNT / "leishanzhe/model"))
)

ROLLOUT_ENV_KEYS = {
    "ADAPTER_BIND_HOST",
    "ADAPTER_PORT",
    "ADAPTER_PUBLIC_HOST",
    "ADAPTER_PUBLIC_PORT",
    "NO_PROXY",
    "OPEN_SANDBOX_API_KEY",
    "OPEN_SANDBOX_PROJECT",
    "SAFACTORY_DOCKER_AUTHS",
    "SWE_AGENT",
    "SWE_AGENT_TIME_BUDGET_SEC",
    "SWE_BOOT_CONCURRENCY",
    "SWE_CC_PROMPT",
    "SWE_EVAL_TIMEOUT_SEC",
    "SWE_TRAIN_PROTOCOL",
    "no_proxy",
}


def configure_rollout_ray_env(ray_env=None, environ=None):
    """Carry coding-agent settings into Slime's explicitly configured actors."""
    if environ is None:
        environ = os.environ
    if ray_env is None:
        from slime.ray import utils as ray_utils

        # Older Slime releases use this shared dictionary when constructing
        # actor runtime environments. Newer releases inherit the Ray job
        # environment directly and no longer expose the dictionary.
        ray_env = getattr(ray_utils, "RAY_DEFAULT_ENV_VARS", None)
    propagated = {
        key: value
        for key, value in environ.items()
        if key in ROLLOUT_ENV_KEYS or key.startswith("SLIME_AGENT_")
    }
    if ray_env is not None:
        ray_env.update(propagated)
    return propagated


def check_data_path(value):
    if not os.path.ismount(DATA_MOUNT):
        raise ValueError(f"Data disk is not mounted: {DATA_MOUNT}")
    path = Path(value).resolve()
    root = OUTPUT_ROOT.resolve()
    if not root.is_relative_to(DATA_MOUNT.resolve()) or not path.is_relative_to(root):
        raise ValueError(f"Output must be under the configured data disk model directory {OUTPUT_ROOT}: {path}")
    if path == root:
        raise ValueError("Use a run subdirectory under the model directory")
    return path


def periodic_action(rollout_id, interval, num_rollout_per_epoch=None, num_rollout=None):
    # Only the checkpoint call passes num_rollout. Evaluation keeps its native
    # cadence, including epoch boundaries; checkpoints ignore epoch/final saves.
    if num_rollout is not None:
        return interval is not None and (rollout_id + 1) % interval == 0
    return _native_periodic_action(rollout_id, interval, num_rollout_per_epoch, num_rollout)


def validate_checkpoint_args(args):
    """Reject settings that would change the promised checkpoint cadence."""
    expected_interval = int(os.environ.get("PPO_EXPECTED_SAVE_INTERVAL", "50"))
    if (
        args.save_interval != expected_interval
        or args.num_steps_per_rollout != 1
        or getattr(args, "release_train", False)
    ):
        raise ValueError(
            f"Requires save_interval={expected_interval}, one update per rollout, "
            "and no release_train"
        )


def parse_native_args(native):
    """Parse the CLI using the lifecycle contract implemented by the image."""
    train_parameters = tuple(inspect.signature(native.train).parameters)
    if train_parameters == ("args",):
        return native.parse_args(), None, False
    if train_parameters == (
        "args",
        "pgs",
        "rollout_manager",
        "num_rollout_per_epoch",
        "restore_plan",
    ):
        args, restore_plan = native.parse_args(return_restore_plan=True)
        return args, restore_plan, True
    raise RuntimeError(f"Unsupported Slime train signature: {train_parameters}")


def main():
    global _native_periodic_action
    configure_rollout_ray_env()
    import train as native

    args, restore_plan, uses_native_main = parse_native_args(native)
    validate_checkpoint_args(args)
    save = check_data_path(args.save)
    # Fail before allocating GPUs if a different image changes the native loop's
    # distinction between its checkpoint call (4 args) and eval call (3 args).
    calls = [node for node in ast.walk(ast.parse(inspect.getsource(native.train)))
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
             and node.func.id == "should_run_periodic_action"]
    if sorted(len(call.args) for call in calls) != [3, 4] or any(call.keywords for call in calls):
        raise RuntimeError("Unsupported Slime train loop: checkpoint scheduling has changed")
    if args.num_rollout is None or args.use_critic or getattr(args, "save_hf", None):
        raise ValueError("Requires a fixed rollout count, actor-only training and Megatron checkpoints")
    interval = int(os.environ.get("PPO_EXPECTED_SAVE_INTERVAL", "50"))
    print(
        f"Checkpoint directory: {save}; save only after steps "
        f"{interval}, {interval * 2}, {interval * 3}, ...",
        flush=True,
    )
    _native_periodic_action = native.should_run_periodic_action
    native.should_run_periodic_action = periodic_action
    if uses_native_main:
        # Slime v0.4 owns placement, recovery and cleanup in main(). Calling
        # train() directly would bypass all four pieces of startup state.
        native.configure_logger()
        native.main(args, restore_plan)
    else:
        native.train(args)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--check-data-root":
        print(f"Data disk output: {check_data_path(sys.argv[2])}")
    else:
        main()
