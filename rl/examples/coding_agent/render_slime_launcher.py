"""Adapt the installed native Slime launcher, rejecting unexpected templates."""

from pathlib import Path
import sys


def render(source):
    def replace_once(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f"Unsupported Slime launcher: expected one {old!r}")
        source = source.replace(old, new)

    # Ray's runtime environment contains credentials; shell tracing would log it.
    replace_once("set -ex\n", "set -eo pipefail\n")
    replace_once("--rollout-num-gpus 64", "--rollout-num-gpus 32")
    replace_once('   --num-rollout 100\n',
                 '   --num-rollout "${NUM_ROLLOUT:-100}"\n')
    replace_once('   --global-batch-size 64\n',
                 '   --global-batch-size "${GLOBAL_BATCH_SIZE:-64}"\n')
    replace_once('   --rollout-batch-size 8\n',
                 '   --rollout-batch-size "${ROLLOUT_BATCH_SIZE:-8}"\n')
    replace_once('   --n-samples-per-prompt 8\n',
                 '   --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT:-8}"\n')
    # H200 jobs expose bond0; the image's eth0 fallback is absent on workers.
    replace_once('export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${MLP_SOCKET_IFNAME:-eth0}}"',
                 'export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${NCCL_SOCKET_IFNAME:-bond0}}"')
    # One rollout must remain one optimizer update for the 50-step cadence.
    replace_once("--num-steps-per-rollout 1", "--num-steps-per-rollout 1")
    replace_once("examples.coding_agent_rl.generate.generate",
                 "examples.coding_agent_rl.slime_sandbox_generate.generate")
    replace_once(
        "   --custom-generate-function-path examples.coding_agent_rl.slime_sandbox_generate.generate\n",
        "   --custom-generate-function-path examples.coding_agent_rl.slime_sandbox_generate.generate\n"
        "   --apply-chat-template\n"
        "   --router-policy \"${ROUTER_POLICY:-manual}\"\n"
        "   --sglang-enable-cache-report\n",
    )
    replace_once('   --ref-load "${REF_MODEL_PATH}"',
                 '   --ref-load "${REF_MODEL_PATH}"\n'
                 '   --save "${SAVE_DIR}"\n   --save-interval 50\n'
                 '   --no-save-optim')
    replace_once(
        '   --save-debug-rollout-data "${RUN_ROOT}/rollout_dumps/rollout_{rollout_id}.pt"\n'
        ')\n\nPERF_ARGS=(',
        ')\n'
        'if [[ -n "${LOAD_DEBUG_ROLLOUT_DATA:-}" ]]; then\n'
        '   ROLLOUT_ARGS+=(--load-debug-rollout-data "$LOAD_DEBUG_ROLLOUT_DATA")\n'
        '   if [[ -n "${LOAD_DEBUG_ROLLOUT_DATA_SUBSAMPLE:-}" ]]; then\n'
        '      ROLLOUT_ARGS+=(--load-debug-rollout-data-subsample "$LOAD_DEBUG_ROLLOUT_DATA_SUBSAMPLE")\n'
        '   fi\n'
        'fi\n\nPERF_ARGS=(',
    )
    source = "\n".join(line for line in source.split("\n")
                       if not line.startswith("export E2B_API_KEY="))
    replace_once('"E2B_API_KEY", "ADAPTER_PUBLIC_HOST",',
                 '"ADAPTER_PUBLIC_HOST", "ADAPTER_PUBLIC_PORT",')
    replace_once('export NO_PROXY="${no_proxy}"',
                 'if [[ -n "${SLIME_AGENT_DOCKER_NO_PROXY_HOST:-}" ]]; then\n'
                 '   export no_proxy="${no_proxy},${SLIME_AGENT_DOCKER_NO_PROXY_HOST}"\n'
                 'fi\n'
                 'export NO_PROXY="${no_proxy}"')
    replace_once(
        '''HOSTFILE="${HOSTFILE:-/root/mpi_rack_hostfile}"
ACTOR_NUM_NODES="${ACTOR_NUM_NODES:-${MLP_WORKER_NUM:-8}}"
ACTOR_NUM_GPUS_PER_NODE="${ACTOR_NUM_GPUS_PER_NODE:-8}"

ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "${ACTOR_NUM_GPUS_PER_NODE}" \\
   --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265

if [[ -f "${HOSTFILE}" ]]; then
  for WORKER_IP in $(awk '{print $1}' "${HOSTFILE}"); do
    [[ -z "${WORKER_IP}" ]] && continue
    [[ "${WORKER_IP}" == "${MASTER_ADDR}" ]] && continue
    echo "Starting Ray worker on ${WORKER_IP}"
    ssh -o StrictHostKeyChecking=no "root@${WORKER_IP}" \\
      "pkill -9 sglang ; ray stop --force ; pkill -9 python ; \\
       ray start --address=${MASTER_ADDR}:6379 --num-gpus ${ACTOR_NUM_GPUS_PER_NODE} \\
         --node-ip-address ${WORKER_IP} --disable-usage-stats" &
  done
  wait
fi

echo "Waiting for Ray cluster to stabilize..."
sleep 30
ray status''',
        '''ACTOR_NUM_NODES="${ACTOR_NUM_NODES:-${MLP_WORKER_NUM:-8}}"
ACTOR_NUM_GPUS_PER_NODE="${ACTOR_NUM_GPUS_PER_NODE:-8}"

ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "${ACTOR_NUM_GPUS_PER_NODE}" \\
   --num-cpus "${SLIME_AGENT_RAY_NUM_CPUS:-80}" --port=6379 \\
   --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265

echo "Waiting for all ${ACTOR_NUM_NODES} replicas to join the Ray cluster"
python3 - "${MASTER_ADDR}" "${ACTOR_NUM_NODES}" "${SLIME_AGENT_RAY_CLUSTER_WAIT_TIMEOUT_S:-900}" <<'PY'
import sys
import time

import ray

head_ip = sys.argv[1]
expected_nodes = int(sys.argv[2])
timeout = int(sys.argv[3])
deadline = time.monotonic() + timeout
ray.init(address=f"{head_ip}:6379", logging_level="ERROR")
try:
    while True:
        alive_nodes = sum(node.get("Alive", False) for node in ray.nodes())
        print(f"Ray nodes ready: {alive_nodes}/{expected_nodes}", flush=True)
        if alive_nodes >= expected_nodes:
            break
        if time.monotonic() >= deadline:
            raise SystemExit(
                f"only {alive_nodes}/{expected_nodes} Ray nodes joined within {timeout}s"
            )
        time.sleep(3)
finally:
    ray.shutdown()
PY
ray status --address="${MASTER_ADDR}:6379"''')
    replace_once('    "no_proxy", "NO_PROXY",',
                 '    "no_proxy", "NO_PROXY",\n'
                 '    "SLIME_AGENT_SANDBOX_BACKEND", "SLIME_AGENT_DOCKER_HOST",\n'
                 '    "SLIME_AGENT_DOCKER_CONCURRENCY", "SLIME_AGENT_DOCKER_CPUS",\n'
                 '    "SLIME_AGENT_DOCKER_MEMORY", "SLIME_AGENT_DOCKER_PULL_POLICY",\n'
                 '    "SLIME_AGENT_DOCKER_NETWORK_MODE",\n'
                 '    "OPEN_SANDBOX_API_KEY", "OPEN_SANDBOX_PROJECT",\n'
                 '    "SAFACTORY_DOCKER_AUTHS",\n'
                 '    "SLIME_AGENT_SAFACTORY_DOMAIN", "SLIME_AGENT_SAFACTORY_PROTOCOL",\n'
                 '    "SLIME_AGENT_SAFACTORY_CONCURRENCY", "SLIME_AGENT_SAFACTORY_CPU",\n'
                 '    "SLIME_AGENT_SAFACTORY_MEMORY", "SLIME_AGENT_SAFACTORY_RUNTIME_IMAGE",\n'
                 '    "SLIME_AGENT_SAFACTORY_RUNTIME_CLASS",\n'
                 '    "SLIME_AGENT_SAFACTORY_NETWORK_ALLOW",\n'
                 '    "SLIME_AGENT_SAFACTORY_TASK_CPUS", "SLIME_AGENT_SAFACTORY_TASK_MEMORY",\n'
                 '    "SLIME_AGENT_SAFACTORY_PULL_POLICY",\n'
                 '    "SLIME_AGENT_SAFACTORY_CONTAINER_START_TIMEOUT_SEC",\n'
                 '    "SLIME_AGENT_SAFACTORY_FILE_COPY_TIMEOUT_SEC",\n'
                 '    "SLIME_AGENT_SAFACTORY_EXEC_ATTEMPTS",\n'
                 '    "SLIME_AGENT_SAFACTORY_PULL_ATTEMPTS",\n'
                 '    "SLIME_AGENT_SAFACTORY_DOCKER_NETWORK_MODE",\n'
                 '    "SLIME_AGENT_SAFACTORY_REGISTRY_HOST",\n'
                 '    "SLIME_AGENT_SAFACTORY_STORAGE_DRIVER",\n'
                 '    "SLIME_AGENT_SAFACTORY_COMMAND_PORT",\n'
                 '    "SLIME_AGENT_SAFACTORY_REQUEST_TIMEOUT_SEC",\n'
                 '    "SLIME_AGENT_SAFACTORY_CREATE_TIMEOUT_SEC",\n'
                 '    "SLIME_AGENT_SAFACTORY_CREATE_ATTEMPTS",\n'
                 '    "SLIME_AGENT_SAFACTORY_POLL_INTERVAL_SEC",\n'
                 '    "SLIME_AGENT_SGLANG_DP_SIZE", "SWE_BOOT_CONCURRENCY",\n'
                 '    "SLIME_AGENT_SANDBOX_LIFETIME_SEC",')
    return source


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(render(Path(sys.argv[1]).read_text()))
