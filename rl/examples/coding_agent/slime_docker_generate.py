"""Use Docker for both agent execution and grading in the image's SWE example."""

import os

from . import generate as original
from .docker_sandbox import DockerSandbox

if os.environ.get("SLIME_AGENT_SANDBOX_BACKEND") != "docker":
    raise RuntimeError("This rollout entrypoint requires SLIME_AGENT_SANDBOX_BACKEND=docker")

# The image binds the provider separately in the rollout and grading modules.
# Keep its existing orchestration, adapters, harness and grading implementation.
if not hasattr(original, "E2BSandbox") or not hasattr(original.swe, "E2BSandbox"):
    raise RuntimeError("Unsupported coding_agent_rl version: sandbox bindings have changed")
original.E2BSandbox = DockerSandbox
original.swe.E2BSandbox = DockerSandbox

generate = original.generate
