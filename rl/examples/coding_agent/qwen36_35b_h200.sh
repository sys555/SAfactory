# Qwen3.6-35B-A3B model arguments with the H200-safe norm specification.
source "${SLIME_HOME}/scripts/models/qwen3.5-35B-A3B.sh"

for ((index = 0; index < ${#MODEL_ARGS[@]}; index++)); do
  if [[ "${MODEL_ARGS[$index]}" == "--spec" ]]; then
    MODEL_ARGS[$((index + 1))]="rl.examples.coding_agent.qwen35_h200_spec"
    MODEL_ARGS[$((index + 2))]="get_qwen3_5_h200_spec"
    break
  fi
done

