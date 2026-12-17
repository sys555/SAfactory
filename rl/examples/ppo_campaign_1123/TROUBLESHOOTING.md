# CyberArena PPO 训练故障排查记录

## 训练配置
- 任务：CyberArena Qwen3.5-9B PPO 4-arena Sandbox 训练
- 配置：4 节点（3 learner + 1 opponent），32 GPU H200
- 模式：Sandbox 模式，通过公网 Gateway 连接

## 问题历史与修复

### 1. ✅ ROLLOUT_TASK_TYPE 被 common.sh 覆盖（已修复）
**问题：** `ROLLOUT_TASK_TYPE=cyber_arena` 被 `common.sh` 中的默认值 `math` 覆盖。

**修复：**
```bash
# env.cyber_9b_32gpu.sh
# 使用强制覆盖语法，不允许回退到默认值
export ROLLOUT_TASK_TYPE=cyber_arena
```

**文件：** `env.cyber_9b_32gpu.sh:5`

---

### 2. ✅ Gateway Proxy 配置错误（已修复）
**问题：** Gateway Proxy 的 `gateway_reverse_proxy.py` 文件路径错误，导致 500 错误。

**修复：**
- 确认文件路径：`/mnt/shared-storage-user/leishanzhe/repo/SAfactory/env/tmax/gateway_reverse_proxy.py`
- 更新 Proxy 服务配置使用正确路径
- 配置公网 URL：`http://s-20261202145226-nhkpv.ailab-evobox.pjh-service.org.cn/v1/sessions`

**相关配置：**
- Gateway Proxy upstream: `http://safactory-cyber-arena-qwen35-9b-gateway.ailab-safeshared.svc:8400`
- K8s Service: `safactory-cyber-arena-qwen35-9b-gateway.ailab-safeshared.svc:8400`

---

### 3. ✅ 缺少 AIEVOBOX 配置（已修复）
**问题：** CyberArena 配置缺少必需的 AIEVOBOX 变量，导致 Rollout Worker 无法连接 Sandbox Gateway。

**修复：** 在 `env.cyber_9b_32gpu.sh` 添加：
```bash
# AIEVOBOX configuration for Sandbox rollout
export AIEVOBOX_GATEWAY_BASE_URL="${CYBER_ARENA_SANDBOX_GATEWAY_BASE_URL%/}"
export AIEVOBOX_GATEWAY_AUTOSTART="1"
export AIEVOBOX_POOL_SIZE="${CYBER_ARENA_SANDBOX_POOL_SIZE}"
export AIEVOBOX_MAX_WORKERS="${CYBER_ARENA_SANDBOX_MAX_WORKERS}"
export AIEVOBOX_LLM_MAX_CONCURRENCY="${CYBER_ARENA_LLM_MAX_CONCURRENCY}"
export AIEVOBOX_LLM_PROXY_WORKERS="${CYBER_ARENA_LLM_MAX_CONCURRENCY}"
export AIEVOBOX_TRAININFO_WORKERS="${CYBER_ARENA_SANDBOX_MAX_WORKERS}"
export AIEVOBOX_POOL_MULTIPLIER="1"
export AIEVOBOX_PUBLIC_GATEWAY_READY_TIMEOUT_S="${CYBER_ARENA_GATEWAY_READY_TIMEOUT_S:-3600}"
export AIEVOBOX_PUBLIC_GATEWAY_POLL_INTERVAL_S="${CYBER_ARENA_GATEWAY_POLL_INTERVAL_S:-5}"
export AIEVOBOX_GATEWAY_MAX_STEPS="${CYBER_ARENA_GATEWAY_MAX_STEPS:-64}"
```

**文件：** `env.cyber_9b_32gpu.sh:25-37`

---

### 4. ✅ Actor 和 Rollout 推理服务器端口冲突（已修复）
**问题：** Actor 和 Rollout 的 ServingCluster 都试图使用端口 4742（SGLang Router），导致启动失败。

**错误信息：**
```
Error starting router: Address already in use (os error 98)
ServingCluster.__init__() failed
```

**根本原因：** 缺少 `SLIME_COLOCATE=false` 配置，导致系统试图在同一节点上启动两个独立的推理服务器。

**修复：** 在 `env.cyber_9b_32gpu.sh` 添加：
```bash
# Separate Actor and Rollout serving clusters to avoid port conflicts
export SLIME_COLOCATE=false
```

**参考：** coding_agent 的配置使用 `SLIME_COLOCATE=false` 来分离 Actor 和 Rollout 推理服务。

**文件：** `env.cyber_9b_32gpu.sh:90`

---

### 5. ⚠️ Ray GCS 连接失败（待解决）
**问题：** Worker 节点无法连接到 Ray Head 节点的 GCS（Global Control Service）。

**错误信息：**
```
Exception: No node info found for head node in GCS. 
Did the head node or gcs start successfully?
Failed to connect to GCS within 60 seconds
```

**可能原因：**
1. Ray Head 节点启动太慢（模型加载、环境初始化）
2. 跨节点网络连接问题
3. Ray GCS 超时配置太短（默认 60 秒）
4. NCCL 网络接口选择问题（参考 TMax 35B 的 TROUBLESHOOTING.md）

**待调查：**
- [ ] 检查 Ray Head 节点（rank 0）的完整启动日志
- [ ] 确认 NCCL 网络接口配置（NCCL_SOCKET_IFNAME）
- [ ] 增加 Ray GCS 超时配置
- [ ] 检查 Ray 版本兼容性

**相关超时配置：**
```bash
PPO_RAY_HEAD_TIMEOUT_S=900  # Worker 等待 Head 的超时
PPO_RAY_CLUSTER_TIMEOUT_S=1200  # 集群就绪超时
```

---

## 配置总结

### 关键环境变量
```bash
# Gateway 配置
CYBER_ARENA_SANDBOX_GATEWAY_BASE_URL=http://s-20261202145226-nhkpv.ailab-evobox.pjh-service.org.cn/v1/sessions
CODING_AGENT_SANDBOX_RANK0_SERVICE_NAME=safactory-cyber-arena-qwen35-9b-gateway
CODING_AGENT_GATEWAY_PORT=8400

# 并发配置
CYBER_PPO_SANDBOX_CONCURRENCY=16
startup_concurrency: 8  # config.cyber_9b_ppo.sandbox.yaml

# Slime 配置
SLIME_COLOCATE=false  # Actor 和 Rollout 分离
ROLLOUT_TASK_TYPE=cyber_arena  # 强制覆盖
```

### GPU 资源分配
```
总计：32 GPU (4 节点 × 8 GPU)
├─ Learner 节点 (rank 0-2): 24 GPU
│  ├─ Actor: 8 GPU
│  ├─ Critic: 8 GPU
│  └─ Rollout: 8 GPU
└─ Opponent 节点 (rank 3): 8 GPU
```

---

## 下次调试步骤

1. **查看 Ray Head 节点日志**
   ```bash
   rjob logs job safactory-cyber-arena-qwen35-9b-ppo-4arena-v1 --namespace ailab-safeshared 2>&1 | grep "eccbc\|NODE_RANK=0" | head -100
   ```

2. **检查 NCCL 配置**
   ```bash
   rjob logs job safactory-cyber-arena-qwen35-9b-ppo-4arena-v1 --namespace ailab-safeshared 2>&1 | grep -i "nccl"
   ```

3. **增加 Ray 超时**（如果需要）
   ```bash
   export PPO_RAY_HEAD_TIMEOUT_S=1800  # 增加到 30 分钟
   ```

4. **参考成功的配置**
   - 查看 coding_agent/env.safactory_v2.sh 的完整配置
   - 对比 TMax 35B 的 Ray 启动流程

---

## 相关文档
- [TMax 35B TROUBLESHOOTING.md](../tmax_35b/TROUBLESHOOTING.md) - NCCL 网络问题
- [TMax 35B Exp2 SANDBOX.md](../tmax_35b_exp2/SANDBOX.md) - Sandbox 架构
- [coding_agent env.safactory_v2.sh](../coding_agent/env.safactory_v2.sh) - 参考配置

---

**最后更新：** 2026-12-03  
**状态：** Ray GCS 连接问题待解决
