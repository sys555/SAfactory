# PatchEval Sandbox PPO 启动说明

本文档对应当前的 `Pi + Sandbox + PPO` 训练入口。训练 GPU 仍由 RJob 调度，但
PatchEval episode 在 Sandbox 中执行；RJob 不是 PatchEval 的环境后端。

Sandbox 使用与 SWE direct 相同的执行方式（`execution_backend=patcheval_direct`）：
加载 AFS 中已有的 CVE 镜像，直接启动 Pi 容器，收集补丁并删除该容器，再交给全新
CVE 容器中的官方 PatchEval oracle。只传递补丁，保留 Pi harness 和官方 PoC/单测判分。
这条路径保留 nested Docker，但不调用 Harbor task/trial、Docker build/commit 或 Compose。
Harbor runtime 镜像和 `NestedDocker` 仅提供基础运行环境。

无需更换下面的训练启动命令。生成器和现有 Sandbox 启动模板默认选择 direct。
`env_params` 可设置 `timeout_s`（整轮，默认 7200 秒）、
`environment_start_timeout_s`（镜像加载及容器初始化阶段，默认 1800 秒）、
`verifier_timeout_s`（官方评测，默认 1800 秒）；Pi 运行上限仍为 2700 秒。
结果包含 `phase_durations_ms`、`last_phase` 和 `phase_log_path`；
日志前缀为 `PATCHEVAL_DIRECT_PHASE`，用于区分镜像加载、agent 与评测卡顿。
模板修改适用于新启动的 episode，已经运行的 Sandbox 需要重新创建才会加载新 runner。

## 1. 运行前提

确认以下资源已经准备好：

- 27B Megatron checkpoint：
  `/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/qwen3_8_27b_megatron`
- Sandbox AFS 中的 Pi runtime：`/sandbox-data/results/patcheval/pi-runtime.tar.gz`
- Sandbox AFS 中的 77 个 PatchEval 镜像缓存：`/sandbox-data/results/patcheval-image-cache`
- PatchEval 专用 secrets 文件：
  `/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/.secrets/safactory-patcheval-sandbox.env`

镜像缓存必须包含 77 个镜像对应的 `.tar` 和 `.json` 文件。Pi runtime、镜像缓存和
checkpoint 都不提交到 Git。

## 2. 配置公网 Gateway

Sandbox 必须访问公网 Gateway，Gateway 再转发到训练任务的 rank-0 Gateway service。
推荐使用 `/v1/sessions` 作为公网地址：

```text
PATCHEVAL_SANDBOX_GATEWAY_BASE_URL=http://<public-gateway-host>/v1/sessions
```

公网反向代理的启动方式如下。`GATEWAY_PROXY_UPSTREAM` 必须是训练 Gateway service
的可达地址，端口固定为 `8400`：

```bash
bash -lc 'export \
GATEWAY_PROXY_UPSTREAM=http://safactory-patcheval-qwen35-9b-gateway.ailab-safeshared.svc:8400 \
GATEWAY_PROXY_PORT=8000; \
exec python3 /mnt/shared-storage-user/leishanzhe/repo/SAfactory/env/tmax/gateway_reverse_proxy.py'
```

然后把反向代理对外暴露的地址写入 `PATCHEVAL_SANDBOX_GATEWAY_BASE_URL`，例如：

```text
http://s-<job-id>.ailab-evobox.pjh-service.org.cn/v1/sessions
```

不要把 `.svc:8400` 的内部地址直接填到 Sandbox 的公网 Gateway 配置中。

## 3. PatchEval 专用 secrets

创建或编辑以下文件（不要使用 SWE/Coding-Agent 的 secrets）：

```text
/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/.secrets/safactory-patcheval-sandbox.env
```

内容只放环境变量，不要提交到仓库：

```bash
OPEN_SANDBOX_PROJECT=ailab-evobox
OPEN_SANDBOX_API_KEY=<patchenv-sandbox-api-key>
PATCHEVAL_SANDBOX_GATEWAY_BASE_URL=http://<public-gateway-host>/v1/sessions
GATEWAY_PROXY_UPSTREAM=http://safactory-patcheval-qwen35-9b-gateway.ailab-safeshared.svc:8400
GATEWAY_PROXY_PORT=8000
```

设置权限并检查变量是否存在（不要打印 key 内容）：

```bash
chmod 600 /mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/.secrets/safactory-patcheval-sandbox.env
set -a
source /mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/.secrets/safactory-patcheval-sandbox.env
set +a
test -n "${OPEN_SANDBOX_API_KEY:-}" && echo 'Sandbox key: ok'
test -n "${PATCHEVAL_SANDBOX_GATEWAY_BASE_URL:-}" && echo 'Gateway URL: ok'
```

## 4. 启动 27B PPO

当前 recipe 使用 64 张 GPU：Actor 32、Critic 16、Rollout 16；训练 TP=4、PP=2，
rollout batch=32、train batch=32、Sandbox 并发=108。每 60 个 optimizer step 保存一次
checkpoint，保存到 `adpc-share` 下的 run 目录。

在可以访问 RJob API 的 terminal 中执行：

```bash
cd /mnt/shared-storage-user/leishanzhe/repo/SAfactory

PPO_RUN_ID=20261201-patcheval-qwen38-27b-base-tp4-pp2-ppo-64gpu-sandbox-r3 \
PPO_RJOB_NAME=ppo-patch27b-tp4pp2-64g-sbox-1201-r3 \
bash rl/examples/patcheval/submit_qwen38_27b_ppo_64gpu_sandbox.sh
```

脚本会自动读取 PatchEval secrets、执行 AFS/Sandbox/Gateway preflight，并生成本次
run 专用的 Pi Sandbox 配置。27B 请求使用 Gateway route `qwen3.8-27b`；不要改成
`model`，否则 Gateway 会返回 `404 model 'model' is not configured`。

成功提交时应看到：

```text
PatchEval 32-GPU Sandbox PPO preflight passed
PPO campaign preflight passed
created rjob_name: ppo-patch27b-tp4pp2-64g-sbox-1201-r3
```

### 4.1 32 卡：base Actor + liuyicong Critic

新增入口不改变旧的 64 卡/base-base 或 32 卡/TP=8 recipe：

```text
env.sandbox.qwen3_8_27b.external_critic.32gpu.sh
submit_qwen38_27b_external_critic_ppo_32gpu_sandbox.sh
megatron_ppo.external_critic.yaml
```

配置为 Actor 8 + Critic 8 + Rollout 16 = **32 卡**，训练 TP=4/PP=2；
两个 batch 均为 32，Sandbox pool/worker 上限=128，启动并发=3。共 300 次 rollout，
每次一个 optimizer step，每 60 step 保存一次 checkpoint。沿用上面的 PatchEval 专用 secrets 和公网 Gateway。
此 32 卡外部 Critic 配方关闭训练前及训练中评测，不启动独立评测 Sandbox 池。
每个 Sandbox 配置 2 核 CPU、4 GiB 内存；128 个实例的资源合计为 256 核、512 GiB，
不含 GPU 训练节点和平台开销。启动并发仅限制同时初始化的实例数。

使用 GPU 租约提交时，设置 `PATCHEVAL_USE_GPU_LEASE=true`；脚本申请四个 8 卡副本，
再向各副本的租约队列提交训练。租约默认 24 小时，到期等待当前训练结束后退出。

```bash
PATCHEVAL_USE_GPU_LEASE=true \
bash rl/examples/patcheval/submit_qwen38_27b_external_critic_ppo_32gpu_sandbox.sh
```

租约记录位于 `logs/patcheval-gpu-leases/<rjob-name>-rank-<rank>/`，包含心跳、任务结果和日志。
用 `PATCHEVAL_GPU_LEASE_TTL_SECONDS` 配置租约时长；相同租约 ID 已存在时拒绝重复提交。

用户提供的源路径为 `/mnt/shared-storage-gpfs2/adpc/liuyicong/weight_slime_qwen27b`；
当前 workspace 和提交脚本使用 `adpc-share` 挂载，实际可读路径是
`/mnt/shared-storage-gpfs2/adpc-share/liuyicong/weight_slime_qwen27b`。
检查时最新为 `iter_0000025`，有 `[1, 5120]` value head，但线性注意力参数名与
当前 Slime 实现不同，embedding 为 `[248832, 5120]`。因此不能只改 `load` 就启动。

提交脚本会在 32 卡 RJob 的 rank 0 上先进行**格式转换**，其余 rank 等待转换完成，随后在同一 RJob 启动训练：

```bash
cd /mnt/shared-storage-user/leishanzhe/repo/SAfactory
bash rl/examples/patcheval/submit_qwen38_27b_external_critic_ppo_32gpu_sandbox.sh
```

转换本身在 CPU 上执行：保留 QG=4、全部 embedding 行和训练好的 value head，映射参数名，
去掉 optimizer/RNG。输出使用 Megatron 原生存储 key 和 TE extra-state；全部 tensor 回读并逐一
比较成功后才发布 tracker。源 checkpoint 不会被修改；已完成且来源相同的转换会在原生回读
验证后复用，未完成或不匹配的输出拒绝覆盖。默认输出：

```text
/mnt/shared-storage-gpfs2/adpc-share/leishanzhe/model/Qwen3.8-27B-liuyicong-critic-qg4-native-v2
```

可用 `PATCHEVAL_EXTERNAL_CRITIC_SOURCE`、`PATCHEVAL_EXTERNAL_CRITIC_CONVERTED_DIR`
覆盖输入/输出，用 `PATCHEVAL_EXTERNAL_CRITIC_REFERENCE` 指定兼容的 BF16 Actor schema，
用 `PATCHEVAL_CONVERSION_PYTHON` 指定有 PyTorch/Megatron 的解释器。
训练时如改了输出，需设置同一个 `PATCHEVAL_EXTERNAL_CRITIC_CONVERTED_DIR`。

也可在现有训练镜像节点上单独转换；完整转换与回读建议至少 128 GiB 主机内存：

```bash
bash rl/examples/patcheval/prepare_qwen38_27b_external_critic.sh
```

若节点未挂载源 checkpoint 所在目录，可先在有源挂载的终端把模型数据块暂存到双方
可见的共享盘，避免复制 optimizer。然后设置上述 SOURCE/CONVERTED_DIR 后运行转换：

```bash
PYTHONPATH=. python3 -m rl.stage_patcheval_critic --source <原始checkpoint> --output <共享暂存目录>
```

`submit_external_critic_conversion.sh` 使用 8 卡节点，转换后执行实际 TP4/PP2 critic 加载验证。
只有原生回读成功并不代表已完成该 8 卡模型加载验证。

默认 run/job 名包含时间戳，也可显式设置 `PPO_RUN_ID`、`PPO_RJOB_NAME`。
提交前会检查 AFS、Sandbox 和 Gateway；RJob 内转换完成后，训练入口再验证转换 manifest 和 checkpoint。
转换失败会终止该任务，不会启动训练。

`megatron_ppo.external_critic.yaml` 使用 argparse **下划线** key，为 critic 设置
`padded_vocab_size: 248832`、`finetune: true`、`no_load_optim: true`、`no_load_rng: true`。
这是用已有 critic 权重初始化新实验，不恢复旧训练的 optimizer 或 step。提交器和
训练入口都会合并该模板，生成 run 目录内的 `megatron_ppo_roles.yaml`，并自动传入：

```bash
python train.py --advantage-estimator ppo --megatron-config-path <run>/megatron_ppo_roles.yaml ...
```

生成器始终以本次运行的 actor/critic load、save 和学习率为准，不会覆盖源权重；
新增权重保存在本次 run 的独立 `actor/`、`critic/` 目录。

## 5. 检查训练

```bash
rjob list --namespace ailab-safeshared | grep ppo-patch27b
rjob logs job ppo-patch27b-tp4pp2-64g-sbox-1201-r3 --namespace ailab-safeshared
```

训练开始后，日志应出现 rollout batch 达到 `32/32`，随后出现 PPO optimizer step。
如果长期显示 `buffer length: 0/32`，先检查 Gateway 日志中的模型名、公网 URL 和
Sandbox session 错误；如果出现 `model 'model' is not configured`，说明仍加载了旧的
generated Sandbox start config。

## 6. 训练中 PatchEval 评测

27B Sandbox recipe 默认每 5 个 optimizer step 做一次同步评测，固定选择 16 个 CVE
环境。评测使用独立的配置和 SQLite 目录，不会把评测轨迹写入 PPO 训练 buffer：

```text
SAFACTORY_EVAL_KIND=patcheval
SAFACTORY_EVAL_INTERVAL=5
SAFACTORY_EVAL_NUM_TASKS=16
AIEVOBOX_EVAL_POOL_SIZE=16
```

评测结果以 `eval/patcheval_validation` 前缀写入日志和 WandB。可通过
`PATCHEVAL_EVAL_INTERVAL`、`PATCHEVAL_EVAL_NUM_TASKS` 和
`PATCHEVAL_EVAL_POOL_SIZE` 覆盖默认值；不要把 SWE-Smith parquet 或 Coding-Agent
validation config 填到 PatchEval recipe。

## 7. 安全要求

- 不要把 `safactory-patcheval-sandbox.env`、API key、AK/SK 或 checkpoint 提交到 Git。
- PatchEval 使用自己的 secrets，不要修改 SWE-smith 或其他训练的 secrets。
- 更换公网 Gateway 或 RJob 名称时，同时更新 secrets 和启动命令中的 run ID；不要复用
  已有 run 的 SQLite DB、日志或 checkpoint 目录。
