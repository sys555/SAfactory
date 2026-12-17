#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# Keep the official Slime Qwen3.5-27B colocated topology while replacing the
# standard rollout function with the coding-agent OpenSandbox direct SDK path.
export SLIME_AGENT_ROLLOUT_PATH=direct-sdk
export SLIME_AGENT_SANDBOX_BACKEND=safactory
export SLIME_AGENT_ACTOR_NUM_NODES="${SLIME_AGENT_ACTOR_NUM_NODES:-4}"
export SLIME_AGENT_ACTOR_NUM_GPUS_PER_NODE="${SLIME_AGENT_ACTOR_NUM_GPUS_PER_NODE:-8}"
export SLIME_AGENT_ROLLOUT_NUM_GPUS="${SLIME_AGENT_ROLLOUT_NUM_GPUS:-32}"
export SLIME_AGENT_TP_SIZE="${SLIME_AGENT_TP_SIZE:-4}"
export SLIME_AGENT_PP_SIZE="${SLIME_AGENT_PP_SIZE:-2}"
export SLIME_AGENT_CP_SIZE="${SLIME_AGENT_CP_SIZE:-4}"
export SLIME_AGENT_ROLLOUT_TP_SIZE="${SLIME_AGENT_ROLLOUT_TP_SIZE:-2}"
export SLIME_AGENT_COLOCATE=1
export SLIME_AGENT_MEMORY_MIB="${SLIME_AGENT_MEMORY_MIB:-1228800}"
export SLIME_AGENT_OPTIMIZER_CPU_OFFLOAD=false
export SLIME_AGENT_GLOBAL_BATCH_SIZE="${SLIME_AGENT_GLOBAL_BATCH_SIZE:-64}"
export SLIME_AGENT_ROLLOUT_BATCH_SIZE="${SLIME_AGENT_ROLLOUT_BATCH_SIZE:-8}"
export SLIME_AGENT_N_SAMPLES_PER_PROMPT="${SLIME_AGENT_N_SAMPLES_PER_PROMPT:-8}"
export SLIME_AGENT_ROLLOUT_TOP_P="${SLIME_AGENT_ROLLOUT_TOP_P:-1.0}"
export SLIME_AGENT_TRAIN_SEED="${SLIME_AGENT_TRAIN_SEED:-1234}"
export SLIME_AGENT_ROLLOUT_SEED="${SLIME_AGENT_ROLLOUT_SEED:-42}"
export SLIME_AGENT_MERGE_TRAJECTORY_SEGMENTS=1
export SLIME_AGENT_EMPTY_SESSION_FATAL=1

export DATA_ROOT="${DATA_ROOT:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/slime-coding-agent-27b-direct-sdk-parity}"
export SLIME_AGENT_RJOB_METADATA_NAME="${SLIME_AGENT_RJOB_METADATA_NAME:-slime-ca-q38-27b-direct-sdk-klmon-1122-r2}"
# The public H Service proxy has this stable Kubernetes Service as its upstream.
export SLIME_AGENT_RANK0_SERVICE_NAME="${SLIME_AGENT_RANK0_SERVICE_NAME:-slime-ca-q38-27b-codex-sbx-adapter}"

exec bash "$SCRIPT_DIR/submit_slime_32gpu.sh"
