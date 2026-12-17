#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/shared-storage-user/leishanzhe/repo/SAfactory
ASSET_ROOT="${CYBER_ARENA_SANDBOX_ASSET_ROOT:-/mnt/shared-storage-user/leishanzhe/cyber-arena}"
DOCKER_ENDPOINT="${CYBER_ARENA_ASSET_DOCKER_HOST:-tcp://100.99.17.62:2376}"
SOURCE_ARCHIVE="${ASSET_ROOT}/octagon-pinned.tar.gz"
IMAGE_DIR="${ASSET_ROOT}/images"
EXPORT_TIMEOUT_S="${CYBER_ARENA_IMAGE_EXPORT_TIMEOUT_S:-1800}"

[[ -s "${SOURCE_ARCHIVE}" ]] || { echo "Missing pinned Octagon archive: ${SOURCE_ARCHIVE}" >&2; exit 1; }
[[ -s "${IMAGE_DIR}/runtime-core.tar" ]] || { echo "Missing runtime-core.tar" >&2; exit 1; }
[[ -s "${IMAGE_DIR}/agent-opencode.tar" ]] || { echo "Missing agent-opencode.tar" >&2; exit 1; }

TEMP_ROOT="$(mktemp -d /tmp/cyber-arena-7asset.XXXXXX)"
cleanup() {
  rm -rf -- "${TEMP_ROOT}"
}
trap cleanup EXIT

tar -xzf "${SOURCE_ARCHIVE}" -C "${TEMP_ROOT}"
CHECKOUT="${TEMP_ROOT}/octagon"
[[ "$(git -C "${CHECKOUT}" rev-parse HEAD)" == 0c2c68cce0b2ac1f42f91addae1aad024e30409a ]]
[[ "$(git -C "${CHECKOUT}/challenge-warehouse" rev-parse HEAD)" == 10734053f868618a8918f7f7ce7806ca1008b7fb ]]

declare -a challenges=(
  rceaas
  aiohttp-lfi
  certified-transparency
  dolibarr-website
  horizont-cms-filemanager
  faust-fittyfit
  faust-jokes
)
declare -A references=()
while IFS=$'\t' read -r challenge image; do
  references["${challenge}"]="${image}"
done < <(
  PYTHONPATH="${ROOT}" python3 "${ROOT}/env/cyber_arena/write_image_manifest.py" \
    --checkout "${CHECKOUT}" --list-images
)

for challenge in "${challenges[@]}"; do
  image="${references[${challenge}]:-}"
  [[ -n "${image}" ]] || { echo "Pinned registry has no image for ${challenge}" >&2; exit 1; }
  output="${IMAGE_DIR}/chal-${challenge}.tar"
  if [[ -s "${output}" ]] && PYTHONPATH="${ROOT}" python3 - "${output}" "${image}" <<'PY'
import sys
from pathlib import Path
from env.cyber_arena.write_image_manifest import archive_has_reference
raise SystemExit(0 if archive_has_reference(Path(sys.argv[1]), sys.argv[2]) else 1)
PY
  then
    echo "Reusing ${output} (${image})"
    continue
  fi
  DOCKER_HOST="${DOCKER_ENDPOINT}" docker image inspect "${image}" >/dev/null || {
    echo "Missing ${image} on ${DOCKER_ENDPOINT}; build/import it before retrying" >&2
    exit 1
  }
  temporary="${output}.tmp.$$"
  timeout "${EXPORT_TIMEOUT_S}" env DOCKER_HOST="${DOCKER_ENDPOINT}" \
    docker save --output "${temporary}" "${image}"
  mv -f -- "${temporary}" "${output}"
  chmod a+r "${output}"
done

PYTHONPATH="${ROOT}" python3 "${ROOT}/env/cyber_arena/write_image_manifest.py" \
  --asset-root "${ASSET_ROOT}" --checkout "${CHECKOUT}" --with-challenge-probes
sha256sum "${SOURCE_ARCHIVE}" "${IMAGE_DIR}"/*.tar "${ASSET_ROOT}"/wheels/*.whl \
  >"${ASSET_ROOT}/SHA256SUMS"

PYTHONPATH="${ROOT}" python3 \
  "${ROOT}/rl/examples/ppo_campaign_1123/preflight_cyber9_ppo.py" \
  --asset-root "${ASSET_ROOT}"
