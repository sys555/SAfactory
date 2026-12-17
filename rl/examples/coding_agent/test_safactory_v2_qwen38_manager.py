import subprocess
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent


class Qwen38ManagerRecipeTests(unittest.TestCase):
    def test_recipe_uses_qwen38_codex_and_128_sandboxes(self):
        env = (HERE / "env.safactory_v2_qwen38_27b.sh").read_text()
        start = (HERE / "coding_agent_start.sandbox.yaml").read_text()

        self.assertIn("models--Qwen--Qwen3.8-27B", env)
        self.assertIn("qwen3_8_27b_megatron", env)
        self.assertIn('export AIEVOBOX_MODE="sandbox"', env)
        self.assertIn('AIEVOBOX_POOL_SIZE="${CODING_AGENT_SANDBOX_POOL_SIZE:-128}"', env)
        self.assertIn('AIEVOBOX_MAX_WORKERS="${CODING_AGENT_SANDBOX_MAX_WORKERS:-${AIEVOBOX_POOL_SIZE}}"', env)
        self.assertIn('export LLM_TOP_P="${LLM_TOP_P:-1.0}"', env)
        self.assertIn('export SAFACTORY_RL_PATCHES="force_log_probs_recompute"', env)
        self.assertNotIn("log_probs_fallback", env)
        self.assertIn("export USE_KL_LOSS=true", env)
        self.assertIn("export KL_LOSS_COEF=0.0", env)
        self.assertIn("export KL_COEF=0.0", env)
        self.assertIn("export WANDB_RANDOM_SUFFIX=false", env)
        self.assertIn('export CODING_AGENT_EPOCH="${CODING_AGENT_EPOCH:-1}"', env)
        self.assertIn('AIEVOBOX_ROLLOUT_WATCHDOG_ENABLED="${CODING_AGENT_ROLLOUT_WATCHDOG_ENABLED:-true}"', env)
        self.assertIn('AIEVOBOX_ROLLOUT_NO_PROGRESS_TIMEOUT_S="${CODING_AGENT_ROLLOUT_NO_PROGRESS_TIMEOUT_S:-1200}"', env)
        self.assertIn('AIEVOBOX_ROLLOUT_HARD_TIMEOUT_S="${CODING_AGENT_ROLLOUT_HARD_TIMEOUT_S:-14400}"', env)
        self.assertIn("openai-codex-0.162.1-linux-x64.tgz", start)

    def test_submit_isolated_from_35b_gateway(self):
        submit = (HERE / "submit_safactory_v2_qwen38_27b_32gpu.sh").read_text()

        self.assertIn("s-20261113131000-q38c1", submit)
        self.assertNotIn("s-20261110170700-8tpq4", submit)
        self.assertIn("slime-ca-q38-27b-codex-manager-1123-r29", submit)
        self.assertIn('"SAFACTORY_RL_PATCHES=force_log_probs_recompute"', submit)
        self.assertIn('"USE_KL_LOSS=true"', submit)
        self.assertIn('"KL_LOSS_COEF=0.0"', submit)
        self.assertIn('"KL_COEF=0.0"', submit)
        self.assertIn("logs/coding_agent_qwen3_8_27b_safactory_v2", submit)
        self.assertIn("CODING_AGENT_SANDBOX_POOL_SIZE=${CODING_AGENT_SANDBOX_POOL_SIZE:-128}", submit)
        self.assertIn("CODING_AGENT_SANDBOX_MAX_WORKERS=${CODING_AGENT_SANDBOX_MAX_WORKERS:-128}", submit)
        self.assertIn("CODING_AGENT_ROLLOUT_WATCHDOG_ENABLED=${CODING_AGENT_ROLLOUT_WATCHDOG_ENABLED:-true}", submit)
        self.assertIn("CODING_AGENT_ROLLOUT_NO_PROGRESS_TIMEOUT_S=${CODING_AGENT_ROLLOUT_NO_PROGRESS_TIMEOUT_S:-1200}", submit)
        self.assertIn("CODING_AGENT_ROLLOUT_HARD_TIMEOUT_S=${CODING_AGENT_ROLLOUT_HARD_TIMEOUT_S:-14400}", submit)
        self.assertIn("CODING_AGENT_EPOCH=${CODING_AGENT_EPOCH:-1}", submit)
        self.assertIn(
            "/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/.secrets/"
            "safactory-sandbox.env",
            submit,
        )

    def test_manager_repairs_sglang_nvml_binding(self):
        prepare = (HERE / "prepare_safactory_v2_training.sh").read_text()

        self.assertIn('NVML_VERSION="${SLIME_AGENT_NVML_VERSION:-13.595.45}"', prepare)
        self.assertIn('"nvidia-ml-py==${NVML_VERSION}"', prepare)
        self.assertIn('pynvml.nvmlDeviceGetMemoryAffinity(', prepare)

    def test_rank0_service_is_periodically_reconciled(self):
        entrypoint = (HERE / "rjob_entrypoint.safactory_v2.sh").read_text()

        self.assertIn("ensure_rank0_service()", entrypoint)
        self.assertIn("CODING_AGENT_RANK0_SERVICE_RECONCILE_INTERVAL_S:-30", entrypoint)
        self.assertIn("rank0-service-reconciler.log", entrypoint)
        self.assertIn('kill "${SERVICE_RECONCILER_PID}"', entrypoint)

    def test_shell_scripts_parse(self):
        for name in (
            "env.safactory_v2_qwen38_27b.sh",
            "submit_safactory_v2_qwen38_27b_32gpu.sh",
            "rjob_entrypoint.safactory_v2.sh",
        ):
            subprocess.run(["bash", "-n", str(HERE / name)], check=True)


if __name__ == "__main__":
    unittest.main()
