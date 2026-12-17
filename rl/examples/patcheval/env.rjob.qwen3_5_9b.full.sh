#!/usr/bin/env bash
#
# =============================================================================
# 正式版本配置 - 300 步完整训练
# =============================================================================
export NUM_ROLLOUT=300                     # 总共 300 步
export SAFACTORY_EVAL_INTERVAL=30          # 每 30 步评测一次
export SAVE_INTERVAL=60                    # 每 60 步保存 checkpoint
export SAFACTORY_EVAL_NUM_TASKS=222        # 每次评测 222 个 held-out 任务
export AIEVOBOX_EVAL_POOL_SIZE=16          # Verified 评测并发度
unset SAFACTORY_EVAL_EXCLUDE_DATASET
export AIEVOBOX_EVAL_MAX_STEPS=64
export AIEVOBOX_EVAL_DB_ROOT="${AIEVOBOX_ROOT}/rl/eval-db"
export WANDB_MODE="${WANDB_MODE:-online}"  # 在线模式，实时上传
export WANDB_GROUP="patcheval_qwen3_5_9b_full"
