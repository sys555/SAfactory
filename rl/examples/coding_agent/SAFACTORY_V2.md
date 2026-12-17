# Slime Coding Agent with SAfactory v2 Sandbox

This is the preferred 32-GPU coding-agent path. Slime performs Qwen3.6-35B-A3B
training and SGLang inference, while SAfactory v2 owns rollout scheduling,
Sandbox allocation, Harbor execution, evaluation, and the rollout buffer.

```text
Slime trainer / SGLang
  -> SAfactory rollout buffer
  -> launcher.py --mode sandbox
  -> SandboxClusterBackend (pool 128)
  -> DeepEnv OpenSandbox
  -> sysbox + Harbor + OfflineCodex + MiMo task image
```

It does not use `SLIME_AGENT_SANDBOX_BACKEND=safactory` or
`slime/examples/coding_agent_rl/safactory_sandbox.py`. Those belong to the
older direct Slime-to-OpenSandbox integration and bypass the SAfactory v2
worker pool.

## Resources

- Training RJob: 4 replicas, 8 GPUs, 82 CPUs and 512 GiB per replica.
- Slime layout: 2 training nodes and 2 rollout nodes.
- Sandbox pool: 128 instances by default, with 16 concurrent creations.
- Each Sandbox: 3 CPUs and 7 GiB, `sysbox-runc`, nested Docker with Harbor.
- Batch: 8 prompts x 8 accepted trajectories; four oversamples per prompt.
- Checkpoints: every 50 optimizer updates.

The OfflineCodex archive and MiMo image manifest are stored in project AFS:

```text
/sandbox-data/coding-agent/toolchain/openai-codex-0.162.1-linux-x64.tgz
/sandbox-data/coding-agent/mimo-v2.6-rl-oss-target-all.txt
```

## Gateway

The dedicated public endpoint is:

```text
http://s-20261110170700-8tpq4.ailab-evobox.pjh-service.org.cn
```

Its reverse proxy upstream must remain:

```text
http://slime-coding-agent-32gpu-exp1-adapter.ailab-safeshared.svc:18001
```

The submission script creates that Service before submission. The rank-0
entrypoint updates its selector using the actual `KUBEBRAIN_REPLICA`, then the
SAfactory buffer server starts the Gateway on port 18001. A 500 response from
the public `/readyz` endpoint while no training RJob exists is expected because
the Service has no backend.

## Submit

```bash
bash /mnt/shared-storage-user/leishanzhe/repo/SAfactory/rl/examples/coding_agent/submit_safactory_v2_32gpu.sh
```

Optional per-run overrides:

```bash
CODING_AGENT_SANDBOX_RJOB_METADATA_NAME=slime-coding-agent-32gpu-exp1-v2 \
CODING_AGENT_SANDBOX_POOL_SIZE=128 \
CODING_AGENT_SANDBOX_MAX_WORKERS=128 \
CODING_AGENT_OVERSAMPLE=4 \
bash /mnt/shared-storage-user/leishanzhe/repo/SAfactory/rl/examples/coding_agent/submit_safactory_v2_32gpu.sh
```

Credentials remain in:

```text
/mnt/shared-storage-user/leishanzhe/.secrets/safactory-sandbox.env
```

The coding-agent Gateway URL is set by the submission script and cannot be
inherited from another experiment's Gateway setting in the shared file.

## Main Files

- `env.safactory_v2.sh`: 35B Slime and SAfactory v2 runtime environment.
- `coding_agent_config.sandbox.yaml`: MiMo dataset and OfflineCodex harness.
- `coding_agent_start.sandbox.yaml`: Sandbox resources and injected runner.
- `config.safactory_v2.yaml`: DeepEnv lifecycle, network, and AFS mounts.
- `rjob_entrypoint.safactory_v2.sh`: four-node Ray, buffer, and trainer startup.
- `submit_safactory_v2_32gpu.sh`: complete RJob submission.

## Verified

- SAfactory configuration and coding-agent tests pass.
- A real v2 `SandboxClusterBackend` instance reached running state.
- AFS Codex archive and 3764-line MiMo image manifest are readable.
- Runner injection and persistent result-directory bootstrap succeed.
- Nested dockerd starts successfully with the `vfs` storage driver.

