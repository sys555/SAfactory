# SAfactory Coding-agent RL 轨迹分析

统计范围：2026-10-23 19:23 至 2026-10-26 11:43 HKT。主训练 Job 为
`d03a45dede1e4d3db2a46cb3f55f6bef`，模型为 Qwen3.8-27B，共完成 201 个
rollout step。

本报告以训练 SQLite 的 `session_steps` 为主口径，以 W&B 历史和
`env/coding_agent/results/d03a45dede1e4d3db2a46cb3f55f6bef/` 文件产物交叉验证。

## 总览

| 指标 | SQLite 训练口径 |
| --- | ---: |
| LLM step 记录 | 628,611 |
| 不同会话 | 14,955 |
| 终态会话 | 14,881 |
| 未到终态会话 | 74 |
| 不同 GRPO group | 1,894 |
| 不同任务 | 1,892 |
| Reward 10 / Reward 0 | 9,139 / 5,742 |
| 平均 reward | 6.14 / 10 |
| 终态成功 / 截断 | 14,165 / 716 |

SQLite 中 14,881 个终态会话的平均 LLM 轮数为 42.0，中位数 45，P90 为 64；
最大值 64，达到配置的 gateway step 上限。

## Reward 趋势

| Weight version | 会话数 | 平均 reward |
| --- | ---: | ---: |
| 1-20 | 1,457 | 5.88 |
| 21-40 | 1,331 | 5.74 |
| 41-60 | 1,273 | 5.29 |
| 61-80 | 1,330 | 6.35 |
| 81-100 | 1,340 | 6.08 |
| 101-120 | 1,309 | 6.50 |
| 121-140 | 1,367 | 6.75 |
| 141-160 | 1,301 | 6.90 |
| 161-180 | 1,392 | 6.64 |
| 181-200 | 2,085 | 7.29 |
| 201-202 | 83 | 8.31 |

Reward 并非没有上涨：前 20 个版本均值为 5.88，最后 20 个版本均值为
7.40。W&B 的实际训练 batch 也从前 20 个 rollout 的 5.97 上升到最后 20 个
rollout 的 6.73。单步 batch 只有 64 条且奖励为二值 0/10，因此单点波动明显；
例如第 201 步为 4.375，不能代表整体趋势。

## GRPO Group

| Group 类型 | 数量 | 占 1,640 个完整 group |
| --- | ---: | ---: |
| 混合 reward，可产生相对优势 | 1,080 | 65.9% |
| 全部 reward=0 | 145 | 8.8% |
| 全部 reward=10 | 415 | 25.3% |
| 相同 reward 合计 | 560 | 34.1% |

共有 1,640 个 group 至少包含 8 条终态轨迹，另有 254 个 group 未凑满 8 条。
当前 `DAPO_filter=false`，相同 reward 的 group 不会因此被过滤。它们被选入训练
batch 后，GRPO 组内去均值的 advantage 为 0；因此约三分之一完整终态 group 是
无直接策略梯度的候选数据。

## 文件产物

| 指标 | 结果目录口径 |
| --- | ---: |
| 会话目录 | 14,384 |
| `safactory_result.json` | 14,260 |
| 成功 / 失败 / 截断 | 14,190 / 31 / 39 |
| 原始 reward 1 / 0 | 9,154 / 5,106 |
| 声明轨迹路径 | 14,237（99.8%） |
| 实体 `trajectory.json` | 14,311 |
| 不同任务 | 1,896 |

文件轨迹平均包含 46.6 个 step，中位数 49，P90 为 67。这里包含 system/user
输入等 Harbor 消息，所以会高于 SQLite 的 LLM step，不能直接比较。单次环境运行
耗时中位数为 578 秒，P90 为 922 秒。

文件结果少于 SQLite 终态会话，是因为环境文件落盘与数据库终态提交不是同一个
原子操作；训练分析应以 SQLite 为准，文件目录用于轨迹复盘。

## 训练信号判断

- 训练链路有效：reward 总体上升，前后 20 个版本提高约 1.51 分。
- 有效 group 比例偏低：34.1% 的完整 group 奖励完全一致，组内 advantage 为 0。
- 策略探索快速下降：W&B 的 entropy 均值从前 20 步 0.427 降至后 20 步
  0.047；同期 KL 从 0.001 增至 0.102。
- 当前配置使用二值 0/10 reward，并关闭 GRPO std normalization；slime
  Coding-agent 示例使用 0/1 reward，并默认开启 std normalization。
- `TRAJ_TRUNCATION_MAX_SEQ_LEN=8192` 虽然仍在配置中，但对应
  `traj_truncation.py` 已删除，当前 `sitecustomize.py` 也未加载该补丁。W&B 实测训练
  response length 约为 31K-41K；`MAX_TOKENS_PER_GPU=8192` 是动态 microbatch
  预算，不是实际序列截断。

结论：本轮并非“reward 不涨”，而是前 60 个版本先下降、随后持续恢复并提升；主要
效率问题是相同奖励 group 占比随训练上升，以及 rollout 平均落后当前权重约 2.25
个版本。后续应优先增加固定验证集曲线、记录每步 mixed-group 比例，并对 GRPO
reward normalization 和 rollout 新鲜度做对照实验。

## 口径修正

旧报告误将 10 月 21-22 日 Job `572d78c39f5e4cefb40fe2ad0902bb9f` 的 277 份
失败结果当成全量训练。该 Job 仅是早期 gateway 404/超时快照，不纳入本报告主统计。
