# Coding Agent RL

## Direct-SDK precision comparison

Use `submit_direct_sdk_parity_32gpu.sh` for the Qwen3.8-27B comparison run
that must not depend on SAfactory Gateway, SQLite, or Buffer Server. It uses
Slime's native coding-agent generator and verifier, while sandbox lifecycle,
exec and file operations go directly through the OpenSandbox SDK.

The parity wrapper fixes the comparison-sensitive settings to 16 actor GPUs,
16 rollout GPUs, TP=4, PP=2, CP=1, 8 prompts x 8 samples, top-p=1, train seed
1234 and rollout seed 42. Complete trajectories are merged into one training
sample, matching the non-segmented training contract.

The sandbox-side Codex process still needs a reachable OpenAI adapter for model
calls. `ADAPTER_PUBLIC_HOST` is therefore a transparent network route to the
native Slime adapter, not the SAfactory application Gateway: it does not own
sessions, write trajectory rows, commit rewards, or alter training samples.

For the current Qwen3.6-35B, four-node training recipe using SAfactory v2's
native Sandbox runtime, see [SAFACTORY_V2.md](SAFACTORY_V2.md). That is the
preferred path. The recipe below is the older Qwen3.8-27B RJob environment.

This is the first SAfactory training recipe for the MiMo Coding Agent
environment. It uses synchronous GRPO with Qwen3.8-27B on three GPU nodes:

- 2 x 8 GPUs for Megatron training (TP=4, PP=2, CP=1, DP=2)
- 1 x 8 GPUs for SGLang rollout
- CPU-only RJobs for Harbor coding environments

Start the buffer server and training driver in separate shells after the
three-node Ray cluster is ready:

```bash
bash rl/run_buffer_server.sh rl/examples/coding_agent/env.rjob.sh
bash rl/run_slime_generator.sh rl/examples/coding_agent/env.rjob.sh
```

The batch defaults match the upstream Coding Agent shape: 8 tasks, 8
trajectories per task, and global batch size 64. This initial recipe does not
claim parity with upstream's 48-GPU fully asynchronous setup. In particular,
it uses SAfactory's synchronous rollout buffer and truncates trajectories to
8192 tokens for training memory safety while preserving the full environment
trajectory for reward calculation.

The live training dashboard includes Coding Agent alongside TMax. Start it from
the repository root with `python rl/rollout_dashboard/server.py --port 8765`.
