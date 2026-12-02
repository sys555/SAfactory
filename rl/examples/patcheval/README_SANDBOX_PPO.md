# PatchEval Sandbox PPO 启动说明

本文档对应当前的 `Pi + Sandbox + PPO` 训练入口。训练 GPU 仍由 RJob 调度，但
PatchEval episode 在 Sandbox 中执行；RJob 不是 PatchEval 的环境后端。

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

## 5. 检查训练

```bash
rjob list --namespace ailab-safeshared | grep ppo-patch27b
rjob logs job ppo-patch27b-tp4pp2-64g-sbox-1201-r3 --namespace ailab-safeshared
```

训练开始后，日志应出现 rollout batch 达到 `32/32`，随后出现 PPO optimizer step。
如果长期显示 `buffer length: 0/32`，先检查 Gateway 日志中的模型名、公网 URL 和
Sandbox session 错误；如果出现 `model 'model' is not configured`，说明仍加载了旧的
generated Sandbox start config。

## 6. 安全要求

- 不要把 `safactory-patcheval-sandbox.env`、API key、AK/SK 或 checkpoint 提交到 Git。
- PatchEval 使用自己的 secrets，不要修改 SWE-smith 或其他训练的 secrets。
- 更换公网 Gateway 或 RJob 名称时，同时更新 secrets 和启动命令中的 run ID；不要复用
  已有 run 的 SQLite DB、日志或 checkpoint 目录。
