"""Reject stale generated configs before starting a Pi training job."""
import sys
import os
from pathlib import Path

import yaml

mode = os.environ.get("PATCHEVAL_CONFIG_MODE", "rjob")
if mode not in {"rjob", "sandbox"}:
    raise SystemExit("Invalid PATCHEVAL_CONFIG_MODE")
path = Path(sys.argv[1]) / f"patcheval_start.{mode}.yaml"
try:
    agents = yaml.safe_load(path.read_text())["agents"]
    if not agents or any(
        Path(agent["container"]["runner_entrypoint"]["source"]).name != ("sandbox_runner.py" if mode == "sandbox" else "pi_runner.py")
        or not agent["container"]["env"].get("PATCHEVAL_PI_RUNTIME_ROOT")
        for agent in agents.values()
    ):
        raise ValueError("not a Pi config or missing Pi runtime")
except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
    print(f"Invalid PatchEval Pi config {path}: {exc}; regenerate with --baseline pi", file=sys.stderr)
    sys.exit(1)
