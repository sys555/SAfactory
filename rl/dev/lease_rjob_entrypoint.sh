#!/usr/bin/env bash
# rjob entrypoint. The worker process stays up for LEASE_TTL_SECONDS so later
# `lease_runner.py submit` calls reuse this allocation. It does not hold GPU
# memory while no test is running.
set -euo pipefail

ROOT=/mnt/shared-storage-user/leishanzhe/repo/SAfactory
: "${NODE_RANK:?NODE_RANK is required}"
LEASE_ID="${LEASE_ID:-${LEASE_BASE_ID:?LEASE_ID or LEASE_BASE_ID is required}-rank-${NODE_RANK}}"
LEASE_ROOT="${LEASE_ROOT:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/rl-lease}"
LEASE_TTL_SECONDS="${LEASE_TTL_SECONDS:-21600}"

mkdir -p "${LEASE_ROOT}"
exec python3 "${ROOT}/rl/dev/lease_runner.py" \
  --root "${LEASE_ROOT}" \
  --lease-id "${LEASE_ID}" \
  worker \
  --ttl-seconds "${LEASE_TTL_SECONDS}" \
  --reset-ttl
