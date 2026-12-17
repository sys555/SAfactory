"""Bind native Slime coding-agent rollout modules to the selected sandbox."""

import os

from .docker_sandbox import SandboxBackend
from . import generate as original
from .trajectory_merge import merge_trajectory_samples

# Support both the older image module (which imported E2BSandbox directly) and
# the newer provider selector without forking the native rollout implementation.
original.E2BSandbox = SandboxBackend
original.SandboxBackend = SandboxBackend
original.swe.E2BSandbox = SandboxBackend
original.swe.SandboxBackend = SandboxBackend

_original_adapter_init = original._AdapterService.__init__


def _adapter_init_with_public_port(self, args):
    _original_adapter_init(self, args)
    public_port = os.environ.get("ADAPTER_PUBLIC_PORT", "").strip()
    public_host = os.environ.get("ADAPTER_PUBLIC_HOST", "").strip()
    if public_host and public_port:
        self.adapter_url = f"http://{public_host}:{int(public_port)}"
        original.logger.info("[coding_agent_rl] effective external adapter=%s", self.adapter_url)


original._AdapterService.__init__ = _adapter_init_with_public_port


async def generate(args, base_sample, sampling_params, evaluation=False):
    samples = await original.generate(
        args,
        base_sample,
        sampling_params,
        evaluation=evaluation,
    )
    merge_enabled = os.environ.get("SLIME_AGENT_MERGE_TRAJECTORY_SEGMENTS", "1") != "0"
    if evaluation or not merge_enabled or len(samples) <= 1:
        return samples

    merged = merge_trajectory_samples(samples)
    stats = merged.metadata["trajectory_merge"]
    original.logger.info(
        "[coding_agent_rl] trajectory merge: samples=%d->1 final_tokens=%d "
        "matched_train_tokens=%d unmatched_train_tokens=%d",
        stats["source_samples"],
        stats["final_tokens"],
        stats["matched_train_tokens"],
        stats["unmatched_train_tokens"],
    )
    return [merged]

