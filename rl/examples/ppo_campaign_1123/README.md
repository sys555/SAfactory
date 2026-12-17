# PPO campaign: 2026-11-23 to 2026-11-29

This directory turns the requested GPU schedule into three classic PPO recipes.
All recipes use an independent actor and critic initialized from the same model
family, GAE (`gamma=1`, `lambda=1`), verifier rewards scaled to `[0, 1]`, actor
LR `5e-7`, critic LR `1e-6`, value clip `0.2`, policy clip `0.2/0.28`, sequence
mean loss, and no KL penalty.

The current `/root/slime` train loop performs one optimizer pass per collected
batch. This campaign therefore does not claim the two PPO update epochs used by
Endless Terminals; adding a second pass requires a Slime train-loop change plus
old-policy log-probability retention, not only an environment flag.

## Resource contract

| Dates | Workload | Actor | Critic | Rollout | Frozen opponent | Total |
|---|---|---:|---:|---:|---:|---:|
| 11/23 | SWE-Smith Coding-Agent, Qwen3.8-27B | 32 | 16 | 48 | 0 | 96 |
| 11/24-11/27 | continue SWE-Smith PPO | 32 | 16 | 48 | 0 | 96 |
| 11/24-11/27 | CyberArena, two Qwen3.5-9B policies | 8 | 8 | 8 | 8 | 32 |
| 11/28-11/29 | CyberArena, two Qwen3.8-27B policies | 32 | 8 | 32 | 8 | 80 |

Slime creates independent actor and critic training placement groups. The 27B
Coding-Agent stage uses four 8-GPU actor replicas and two 8-GPU critic replicas;
both data-parallel sizes divide its global batch of 128. Rollout sampling and
Megatron recomputation both use `top_p=1.0` because the SAfactory trajectory
path does not retain top-p nucleus metadata.

## SWE-Smith Coding-Agent

The internal SWE-Smith images select 39,406 tasks from 138 repositories. They
are deterministically partitioned by `extra_info.instance_id`: 35,466 tasks
are available to PPO and 3,940 tasks are held out for validation. The split
uses the lowest SHA-256 ranks of `20261125 + NUL + instance_id`, so it is stable
across source row ordering. Training and validation use separate parquet files
and YAML configs. The PPO preflight verifies checksums, counts, and zero ID
overlap before any Ray workers start.

Create or re-verify the split manually with:

```bash
python env/coding_agent/prepare_swe_smith_dataset.py create
python env/coding_agent/prepare_swe_smith_dataset.py verify \
  --training-config rl/examples/ppo_campaign_1123/coding_agent_9b_config.sandbox.yaml
```

The held-out config is
`env/coding_agent/coding_agent_swe_smith.validation.rjob.yaml`. Coding PPO
can use Slime's blocking evaluation hook at an explicit rollout cadence:
training pauses, the training producer is drained, 32 held-out tasks run on
the current Actor/SGLang weights, and training resumes afterward. Validation
uses a distinct SQLite database, job session, progress state, and YAML config;
its trajectories never enter the PPO data buffer. Override the cadence and
sample size with `CODING_PPO_EVAL_INTERVAL` and
`CODING_PPO_EVAL_NUM_TASKS`; evaluation is disabled when the interval is empty.
Each run records the deterministic task subset and digest beside its eval DB.

Before training, verify one official bug patch through the same Sandbox/sysbox
and nested-Docker path used by rollout workers:

```bash
set -a
source /mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/.secrets/safactory-sandbox.env
set +a
python env/coding_agent/smoke_swe_smith_gold_sandbox.py
```

Before allocating the full 96-GPU 27B job, run the Qwen3.5-9B PPO smoke stage.
It uses 8 actor, 8 critic, and 8 rollout GPUs, and runs four real rollout rounds.
Each round collects 64 distinct tasks with one trajectory each, then performs
two optimizer steps of 32 trajectories. The first round is critic-only warmup,
so the remaining three exercise both optimizers:

```bash
bash rl/examples/ppo_campaign_1123/submit_rjob.sh coding9
```

Build a 12-node, 8-GPU-per-node Ray cluster, then run:

```bash
export PPO_RUN_ID=20261123-coding-agent-27b
bash rl/examples/ppo_campaign_1123/run_phase.sh \
  rl/examples/ppo_campaign_1123/env.coding_agent_27b_96gpu.sh
```

Alternatively, submit that 96-GPU learner/rollout cluster directly:

```bash
bash rl/examples/ppo_campaign_1123/submit_rjob.sh coding27
```

Continuation must load actor and critic checkpoints from the same completed
rollout. `CODING_PPO_NUM_ROLLOUT` is the absolute final rollout id, not the
number of additional updates:

```bash
export PPO_RUN_ID=20261123-coding-agent-27b
export CODING_PPO_ACTOR_LOAD_DIR=/path/to/completed/actor
export CODING_PPO_CRITIC_LOAD_DIR=/path/to/completed/critic
export CODING_PPO_NUM_ROLLOUT=500
bash rl/examples/ppo_campaign_1123/run_phase.sh \
  rl/examples/ppo_campaign_1123/env.coding_agent_27b_96gpu.sh
```

## CyberArena / Octagon

One Octagon match may contribute tokens to only one learner. The other policy
must remain frozen for that PPO phase. Bilateral training therefore alternates:

1. Serve frozen B, train A, and save A actor plus A critic.
2. Export the completed A actor checkpoint to HF format and serve it frozen.
3. Train B against frozen A, saving B actor plus B critic.
4. Repeat from a synchronized pair of completed snapshots.

Start the frozen endpoint on its reserved 8-GPU node (the model uses TP=4):

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
  bash rl/examples/ppo_campaign_1123/serve_opponent.sh /path/to/frozen-hf 30000
export RL_OPPONENT_BASE_URL=http://OPPONENT_HOST:30000/v1
```

The current 9B recipe trains on the four staged arenas: `rceaas`,
`horizont-cms-filemanager`, `faust-fittyfit`, and `faust-jokes`. Each arena has
both learner seats, uses OpenCode on both sides, and runs as one 1200-second
round in an independent Sandbox.

The PPO batch contract is one trajectory per prompt, eight prompts per rollout,
and global batch eight. The Sandbox pool and worker count are 16; model resources
are 8 actor, 8 critic, 8 rollout, and 8 frozen-opponent GPUs. The combined RJob
therefore requests four 8-GPU nodes from `safeshared_sp_gpu`.
Actor and critic checkpoints are saved every 60 optimizer steps under
`/mnt/shared-storage-user/evobox-share/leishanzhe/model`.

Verify the four image shards against their shared SHA256 inventory before
submission:

```bash
python3 rl/examples/ppo_campaign_1123/preflight_cyber9_ppo.py
```

Submit one 9B phase as a 32-GPU combined learner/opponent gang:

The 9B actor and critic use the same converted Megatron checkpoint for their
initial backbones. Prepare it once if it is not already present:

```bash
SLIME_HOME=/root/slime \
  bash rl/convert_hf_to_megatron_qwen3_5_9b.sh
```

```bash
export CYBER_PPO_LEARNER_ID=a
export PPO_RUN_ID=cyber-9b-ppo-4arena-a-phase1
bash rl/examples/ppo_campaign_1123/submit_cyber9_combined_rjob.sh
```

The generic stage command delegates to the same combined submission, so there
is only one Cyber 9B resource and preflight contract:

```bash
bash rl/examples/ppo_campaign_1123/submit_rjob.sh cyber9
```

Three nodes form the learner Ray cluster and rank 3 serves the frozen opponent;
the endpoint is exchanged through the shared campaign path.

For 11/28, start from a Qwen3.8-27B checkpoint, preferably the completed MiMo
27B actor. A Qwen3.5-9B checkpoint is architecture-incompatible and cannot be
loaded into Qwen3.8-27B. The 9B trajectories can be retained as replay or SFT
data, but the 27B actor and critic need 27B initialization:

```bash
export CYBER_PPO_LEARNER_ID=a
export PPO_RUN_ID=20261128-cyber-27b-a-phase1
export CYBER_PPO_27B_ACTOR_LOAD_DIR=/path/to/qwen3.8-27b-megatron
bash rl/examples/ppo_campaign_1123/run_phase.sh \
  rl/examples/ppo_campaign_1123/env.cyber_27b_80gpu.sh
```

For the 27B Cyber stage, `submit_rjob.sh cyber27` requests the 72-GPU learner
cluster; together with the reserved 8-GPU opponent node this is the scheduled
80 GPUs.

CyberArena currently permits one match per dedicated Octagon checkout because
of fixed Docker networks and its checkout lock. The GPU recipe does not remove
that environment bottleneck. Multiple concurrent matches require isolated
Octagon hosts/checkouts before increasing `AIEVOBOX_POOL_SIZE`.

