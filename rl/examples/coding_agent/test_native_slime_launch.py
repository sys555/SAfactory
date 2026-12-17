"""CPU checks for checkpoint cadence and MiMo hidden-test evaluation."""

import ast
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import render_slime_launcher
import slime_train_50step as entrypoint

REPO = Path(__file__).resolve().parents[3]
DATA_ROOT = entrypoint.OUTPUT_ROOT / "slime-coding-agent-35b"


def v040_train(args, pgs, rollout_manager, num_rollout_per_epoch, restore_plan):
    should_run_periodic_action(0, None, num_rollout_per_epoch)
    should_run_periodic_action(0, args.save_interval, num_rollout_per_epoch, args.num_rollout)


class LauncherRenderTests(unittest.TestCase):
    def test_rollout_manager_receives_public_adapter_and_sandbox_env(self):
        ray_env = {"RAY_USE_UVLOOP": "0"}
        propagated = entrypoint.configure_rollout_ray_env(
            ray_env,
            {
                "ADAPTER_PUBLIC_HOST": "coding.example.org",
                "ADAPTER_PUBLIC_PORT": "80",
                "OPEN_SANDBOX_API_KEY": "test-key",
                "SLIME_AGENT_SAFACTORY_CONCURRENCY": "128",
                "UNRELATED": "do-not-copy",
            },
        )
        self.assertEqual(
            propagated,
            {
                "ADAPTER_PUBLIC_HOST": "coding.example.org",
                "ADAPTER_PUBLIC_PORT": "80",
                "OPEN_SANDBOX_API_KEY": "test-key",
                "SLIME_AGENT_SAFACTORY_CONCURRENCY": "128",
            },
        )
        self.assertEqual(ray_env["ADAPTER_PUBLIC_PORT"], "80")
        self.assertNotIn("UNRELATED", ray_env)

    def test_newer_slime_without_default_ray_env_uses_inherited_environment(self):
        slime = ModuleType("slime")
        ray = ModuleType("slime.ray")
        utils = ModuleType("slime.ray.utils")
        ray.utils = utils
        slime.ray = ray
        with patch.dict(
            sys.modules,
            {"slime": slime, "slime.ray": ray, "slime.ray.utils": utils},
        ):
            propagated = entrypoint.configure_rollout_ray_env(
                environ={"OPEN_SANDBOX_API_KEY": "test-key", "UNRELATED": "ignored"}
            )
        self.assertEqual(propagated, {"OPEN_SANDBOX_API_KEY": "test-key"})

    def test_entrypoint_prefers_platform_routable_replica_ip(self):
        entrypoint_source = (Path(__file__).with_name("slime_32gpu_entrypoint.sh")).read_text()
        self.assertIn('getent ahostsv4 "$(hostname)"', entrypoint_source)
        self.assertIn('10\\.244', entrypoint_source)
        self.assertIn('LOCAL_IP="${SOCKET_IP:-${HOST_IP:-$FALLBACK_IP}}"', entrypoint_source)

    def test_rendered_launcher_uses_rjob_ray_workers_without_hostfile(self):
        source = (REPO.parent / "slime/examples/coding_agent_rl/run_qwen36_35b_a3b_swe_8nodes.sh").read_text()
        rendered = render_slime_launcher.render(source)
        self.assertIn("set -eo pipefail\n", rendered)
        self.assertNotIn("set -ex", rendered)
        self.assertIn(
            '--spec "slime_plugins.models.qwen3_5" "get_qwen3_5_spec"',
            rendered,
        )
        self.assertIn('   --num-rollout "${NUM_ROLLOUT:-100}"', rendered)
        self.assertIn('   --global-batch-size "${GLOBAL_BATCH_SIZE:-64}"', rendered)
        self.assertIn('   --rollout-batch-size "${ROLLOUT_BATCH_SIZE:-8}"', rendered)
        self.assertIn('   --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT:-8}"', rendered)
        self.assertIn("   --apply-chat-template", rendered)
        self.assertIn('   --router-policy "${ROUTER_POLICY:-manual}"', rendered)
        self.assertIn("   --sglang-enable-cache-report", rendered)
        self.assertIn('ROLLOUT_ARGS+=(--load-debug-rollout-data "$LOAD_DEBUG_ROLLOUT_DATA")', rendered)
        self.assertIn(
            'ROLLOUT_ARGS+=(--load-debug-rollout-data-subsample "$LOAD_DEBUG_ROLLOUT_DATA_SUBSAMPLE")',
            rendered,
        )
        self.assertNotIn("   --transformer-impl local", rendered)
        self.assertNotIn("   --no-rope-fusion", rendered)
        self.assertNotIn("   --no-gradient-accumulation-fusion", rendered)
        self.assertIn("   --moe-token-dispatcher-type flex", rendered)
        self.assertIn("   --moe-enable-deepep", rendered)
        self.assertNotIn('"SLIME_USE_LOCAL_MULTI_TENSOR_OPS"', rendered)
        self.assertIn("-- python3 -u train.py", rendered)
        self.assertIn('GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${NCCL_SOCKET_IFNAME:-bond0}}"', rendered)
        self.assertNotIn('GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${MLP_SOCKET_IFNAME:-eth0}}"', rendered)
        self.assertNotIn("mpi_rack_hostfile", rendered)
        self.assertNotIn("Starting Ray worker on", rendered)
        self.assertNotIn("ssh -o StrictHostKeyChecking", rendered)
        self.assertIn("Ray nodes ready: {alive_nodes}/{expected_nodes}", rendered)
        self.assertIn('--num-cpus "${SLIME_AGENT_RAY_NUM_CPUS:-80}"', rendered)
        self.assertIn('"SLIME_AGENT_SAFACTORY_CONTAINER_START_TIMEOUT_SEC"', rendered)
        self.assertIn('"SLIME_AGENT_SAFACTORY_FILE_COPY_TIMEOUT_SEC"', rendered)
        self.assertIn('"SLIME_AGENT_SAFACTORY_EXEC_ATTEMPTS"', rendered)
        with tempfile.NamedTemporaryFile("w", suffix=".sh") as output:
            output.write(rendered)
            output.flush()
            subprocess.run(["bash", "-n", output.name], check=True)

    def test_smoke_replay_controls_are_explicit_and_namespaced(self):
        submit = Path(__file__).with_name("submit_slime_32gpu.sh").read_text()
        entrypoint_source = Path(__file__).with_name("slime_32gpu_entrypoint.sh").read_text()
        self.assertIn(
            "/sandbox-data/results/coding-agent-runtime-image-cache-${RJOB_METADATA_NAME}",
            submit,
        )
        self.assertIn("must be a fresh direct child of /sandbox-data/results", submit)
        self.assertIn('SLIME_AGENT_NUM_ROLLOUT="${SLIME_AGENT_NUM_ROLLOUT:-100}"', submit)
        self.assertIn('SLIME_AGENT_GLOBAL_BATCH_SIZE="${SLIME_AGENT_GLOBAL_BATCH_SIZE:-64}"', submit)
        self.assertIn('"SLIME_AGENT_GLOBAL_BATCH_SIZE=$SLIME_AGENT_GLOBAL_BATCH_SIZE"', submit)
        self.assertIn('SLIME_AGENT_ROLLOUT_BATCH_SIZE="${SLIME_AGENT_ROLLOUT_BATCH_SIZE:-8}"', submit)
        self.assertIn('SLIME_AGENT_N_SAMPLES_PER_PROMPT="${SLIME_AGENT_N_SAMPLES_PER_PROMPT:-8}"', submit)
        self.assertIn(
            'SLIME_AGENT_CODEX_EXTRA_ARGS="${SLIME_AGENT_CODEX_EXTRA_ARGS:---dangerously-bypass-approvals-and-sandbox --enable unified_exec -c model_reasoning_effort=medium}"',
            submit,
        )
        self.assertIn('"SLIME_AGENT_CODEX_EXTRA_ARGS=$SLIME_AGENT_CODEX_EXTRA_ARGS"', submit)
        self.assertIn('SLIME_AGENT_ROLLOUT_TOP_P="${SLIME_AGENT_ROLLOUT_TOP_P:-1.0}"', submit)
        self.assertIn('"SLIME_AGENT_ROLLOUT_TOP_P=$SLIME_AGENT_ROLLOUT_TOP_P"', submit)
        self.assertIn('SLIME_AGENT_ROUTER_POLICY="${SLIME_AGENT_ROUTER_POLICY:-manual}"', submit)
        self.assertIn('SLIME_AGENT_SGLANG_DP_SIZE="${SLIME_AGENT_SGLANG_DP_SIZE:-1}"', submit)
        self.assertIn("This is the DP width inside each SGLang engine", submit)
        self.assertIn(
            'SLIME_AGENT_MERGE_TRAJECTORY_SEGMENTS="${SLIME_AGENT_MERGE_TRAJECTORY_SEGMENTS:-1}"',
            submit,
        )
        self.assertIn(
            'SLIME_FORK_MERGE_MAX_RESPONSE_TOKENS="${SLIME_AGENT_FORK_MERGE_MAX_RESPONSE_TOKENS:-8193}"',
            submit,
        )
        self.assertIn(
            '"SLIME_AGENT_MERGE_TRAJECTORY_SEGMENTS=$SLIME_AGENT_MERGE_TRAJECTORY_SEGMENTS"',
            submit,
        )
        self.assertIn(
            '"SLIME_FORK_MERGE_MAX_RESPONSE_TOKENS=$SLIME_FORK_MERGE_MAX_RESPONSE_TOKENS"',
            submit,
        )
        self.assertIn('SWE_BOOT_CONCURRENCY="${SWE_BOOT_CONCURRENCY:-8}"', submit)
        self.assertIn('SLIME_AGENT_LOAD_DEBUG_ROLLOUT_DATA="${SLIME_AGENT_LOAD_DEBUG_ROLLOUT_DATA:-}"', submit)
        self.assertIn(
            'SLIME_AGENT_LOAD_DEBUG_ROLLOUT_DATA_SUBSAMPLE="${SLIME_AGENT_LOAD_DEBUG_ROLLOUT_DATA_SUBSAMPLE:-}"',
            submit,
        )
        self.assertIn('export NUM_ROLLOUT="${SLIME_AGENT_NUM_ROLLOUT:-100}"', entrypoint_source)
        self.assertIn('export GLOBAL_BATCH_SIZE="${SLIME_AGENT_GLOBAL_BATCH_SIZE:-64}"', entrypoint_source)
        self.assertIn('export ROLLOUT_BATCH_SIZE="${SLIME_AGENT_ROLLOUT_BATCH_SIZE:-8}"', entrypoint_source)
        self.assertIn('export N_SAMPLES_PER_PROMPT="${SLIME_AGENT_N_SAMPLES_PER_PROMPT:-8}"', entrypoint_source)
        self.assertIn('if [[ -z "${SAFACTORY_DOCKER_AUTHS:-}" ]]', entrypoint_source)
        self.assertIn('"$SCRIPT_DIR/registry_auth.py"', entrypoint_source)
        self.assertIn('export ROLLOUT_TOP_P="${SLIME_AGENT_ROLLOUT_TOP_P:-1.0}"', entrypoint_source)
        self.assertIn('export ROUTER_POLICY="${SLIME_AGENT_ROUTER_POLICY:-manual}"', entrypoint_source)
        self.assertIn(
            'export SLIME_AGENT_SGLANG_DP_SIZE="${SLIME_AGENT_SGLANG_DP_SIZE:-1}"',
            entrypoint_source,
        )
        self.assertIn('export SWE_BOOT_CONCURRENCY="${SWE_BOOT_CONCURRENCY:-8}"', entrypoint_source)
        self.assertIn(
            'export LOAD_DEBUG_ROLLOUT_DATA="${SLIME_AGENT_LOAD_DEBUG_ROLLOUT_DATA:-}"',
            entrypoint_source,
        )
        self.assertIn(
            'export LOAD_DEBUG_ROLLOUT_DATA_SUBSAMPLE="${SLIME_AGENT_LOAD_DEBUG_ROLLOUT_DATA_SUBSAMPLE:-}"',
            entrypoint_source,
        )
        prepare = Path(__file__).with_name("prepare_slime_docker.sh").read_text()
        submit = Path(__file__).with_name("submit_slime_32gpu.sh").read_text()
        self.assertNotIn("qwen35_h200_spec", prepare)
        self.assertNotIn("QWEN35_SPEC", prepare)
        self.assertNotIn("QWEN35_TO_HF", prepare)
        self.assertNotIn("install -m 0644", prepare.split("PYTHONPATH=", 1)[0].replace(
            'install -m 0644 "$DOCKER_BACKEND" "$TARGET/docker_sandbox.py"', ""
        ).replace(
            'install -m 0644 "$SAFACTORY_BACKEND" "$TARGET/safactory_sandbox.py"', ""
        ).replace(
            'install -m 0644 "$GENERATE_IMPL" "$TARGET/generate.py"', ""
        ).replace(
            'install -m 0644 "$TRAJECTORY_MERGE" "$TARGET/trajectory_merge.py"', ""
        ).replace(
            'install -m 0644 "$SCRIPT_DIR/slime_sandbox_generate.py" "$TARGET/slime_sandbox_generate.py"', ""
        ).replace(
            'install -m 0644 "$CODEX_HARNESS" /root/slime/slime/agent/harness/codex.py', ""
        ).replace(
            'install -m 0644 "$OPENAI_ADAPTER" /root/slime/slime/agent/adapters/openai.py', ""
        ).replace(
            'install -m 0644 "$COMMON_ADAPTER" /root/slime/slime/agent/adapters/common.py', ""
        ))
        self.assertIn("from slime_plugins.models.qwen3_5 import get_qwen3_5_spec", prepare)
        self.assertIn("from slime.backends.megatron_utils.megatron_to_hf.qwen3_5 import convert_qwen3_5_to_hf", prepare)
        self.assertIn('install -m 0644 "$CODEX_HARNESS"', prepare)
        self.assertIn('install -m 0644 "$GENERATE_IMPL" "$TARGET/generate.py"', prepare)
        self.assertIn(
            'install -m 0644 "$TRAJECTORY_MERGE" "$TARGET/trajectory_merge.py"',
            prepare,
        )
        self.assertIn('install -m 0644 "$OPENAI_ADAPTER"', prepare)
        self.assertIn('install -m 0644 "$COMMON_ADAPTER"', prepare)
        self.assertIn("rollout.original.HARNESS_CLS is CodexHarness", prepare)
        self.assertIn("rollout.original.ADAPTER_CLS is OpenAIAdapter", prepare)
        self.assertIn('"nvidia-ml-py==$NVML_VERSION"', prepare)
        self.assertIn('pynvml.nvmlDeviceGetMemoryAffinity(', prepare)
        self.assertNotIn("pynvml_compat", prepare)
        self.assertNotIn("SAFACTORY_RL_PATCHES", prepare)
        self.assertIn('SLIME_AGENT_NVML_VERSION="${SLIME_AGENT_NVML_VERSION:-13.595.45}"', submit)

    def test_native_recipe_defaults_to_qwen38_27b_and_codex(self):
        submit = Path(__file__).with_name("submit_slime_32gpu.sh").read_text()
        entrypoint_source = Path(__file__).with_name("slime_32gpu_entrypoint.sh").read_text()
        launcher = Path(__file__).with_name("slime_qwen38_27b_codex_launcher.sh").read_text()

        self.assertIn("models--Qwen--Qwen3.8-27B", submit)
        self.assertIn("qwen3_8_27b_megatron", submit)
        self.assertIn("openai-codex-0.162.1-linux-x64.tgz", submit)
        self.assertIn('SWE_AGENT="${SWE_AGENT:-codex}"', submit)
        self.assertNotIn("SLIME_AGENT_CC_TARBALL", submit)
        self.assertIn('export TP_SIZE="${SLIME_AGENT_TP_SIZE:-4}"', entrypoint_source)
        self.assertIn('export PP_SIZE="${SLIME_AGENT_PP_SIZE:-2}"', entrypoint_source)
        self.assertIn('export CP_SIZE="${SLIME_AGENT_CP_SIZE:-4}"', entrypoint_source)
        self.assertIn('export EP_SIZE=1', entrypoint_source)
        self.assertIn(
            'export ROLLOUT_TP_SIZE="${SLIME_AGENT_ROLLOUT_TP_SIZE:-2}"',
            entrypoint_source,
        )
        self.assertIn(
            'MODEL_SCRIPT="${MODEL_SCRIPT:-$SLIME_DIR/scripts/models/qwen3.5-27B.sh}"',
            launcher,
        )
        self.assertIn('source "$MODEL_SCRIPT"', launcher)
        self.assertIn("examples.coding_agent_rl.slime_sandbox_generate.generate", launcher)
        self.assertIn('export SWE_AGENT=codex', launcher)
        self.assertIn('SERVER_CONCURRENCY="${SERVER_CONCURRENCY:-8}"', launcher)
        self.assertIn('--sglang-server-concurrency "$SERVER_CONCURRENCY"', launcher)
        self.assertIn('--rollout-top-p "${ROLLOUT_TOP_P:-1.0}"', launcher)
        self.assertIn("--use-kl-loss", launcher)
        self.assertIn("--kl-loss-coef 0", launcher)
        self.assertIn("--kl-coef 0", launcher)
        self.assertIn("--no-check-for-nan-in-loss-and-grad", launcher)
        self.assertIn("--no-save-optim", launcher)
        self.assertIn('SLIME_AGENT_OPTIMIZER_CPU_OFFLOAD="${SLIME_AGENT_OPTIMIZER_CPU_OFFLOAD:-false}"', submit)
        self.assertNotIn("--save-debug-rollout-data", launcher)
        self.assertNotIn("$RUN_ROOT/rollout_dumps", launcher)
        self.assertNotIn("--rollout-top-p 0.95", launcher)
        self.assertNotIn("claude_code", launcher)
        with tempfile.NamedTemporaryFile("w", suffix=".sh") as output:
            output.write(launcher)
            output.flush()
            subprocess.run(["bash", "-n", output.name], check=True)

    def test_direct_sdk_recipe_keeps_official_slime_topology_without_gateway(self):
        wrapper = Path(__file__).with_name("submit_direct_sdk_parity_32gpu.sh").read_text()
        submit = Path(__file__).with_name("submit_slime_32gpu.sh").read_text()
        entrypoint_source = Path(__file__).with_name("slime_32gpu_entrypoint.sh").read_text()
        launcher = Path(__file__).with_name("slime_qwen38_27b_codex_launcher.sh").read_text()

        self.assertIn("export SLIME_AGENT_ROLLOUT_PATH=direct-sdk", wrapper)
        self.assertIn("export SLIME_AGENT_SANDBOX_BACKEND=safactory", wrapper)
        self.assertIn('SLIME_AGENT_ACTOR_NUM_NODES:-4', wrapper)
        self.assertIn('SLIME_AGENT_ROLLOUT_NUM_GPUS:-32', wrapper)
        self.assertIn('SLIME_AGENT_MEMORY_MIB:-1228800', wrapper)
        self.assertIn("export SLIME_AGENT_OPTIMIZER_CPU_OFFLOAD=false", wrapper)
        self.assertIn("export SLIME_AGENT_EMPTY_SESSION_FATAL=1", wrapper)
        self.assertIn("slime-ca-q38-27b-direct-sdk-klmon-1122-r2", wrapper)
        self.assertIn("slime-ca-q38-27b-codex-sbx-adapter", wrapper)
        self.assertIn('SLIME_AGENT_CP_SIZE:-4', wrapper)
        self.assertIn("export SLIME_AGENT_COLOCATE=1", wrapper)
        self.assertIn('SLIME_AGENT_N_SAMPLES_PER_PROMPT:-8', wrapper)
        self.assertIn('SLIME_AGENT_TRAIN_SEED:-1234', wrapper)
        self.assertIn('SLIME_AGENT_ROLLOUT_SEED:-42', wrapper)
        self.assertIn("unset AIEVOBOX_GATEWAY_BASE_URL AIEVOBOX_GATEWAY_AUTOSTART", submit)
        self.assertIn("unset AIEVOBOX_GATEWAY_BASE_URL AIEVOBOX_GATEWAY_AUTOSTART", entrypoint_source)
        self.assertIn('--replicas="$SLIME_AGENT_RJOB_REPLICAS"', submit)
        self.assertIn('--memory="$SLIME_AGENT_MEMORY_MIB"', submit)
        self.assertNotIn("run_buffer_server.sh", wrapper)
        self.assertNotIn("rl/slime_generator", wrapper)
        self.assertIn('--rollout-seed "${ROLLOUT_SEED:-42}"', launcher)
        self.assertIn('--seed "${TRAIN_SEED:-1234}"', launcher)
        self.assertIn('MISC_ARGS+=(--rollout-num-gpus "$ROLLOUT_NUM_GPUS")', launcher)

    def test_safactory_v2_explicitly_uses_one_update_per_rollout(self):
        env_source = Path(__file__).with_name("env.safactory_v2.sh").read_text()
        launcher_source = (REPO / "rl/run_slime_generator.sh").read_text()
        self.assertIn("export NUM_STEPS_PER_ROLLOUT=1", env_source)
        self.assertIn(
            'ROLLOUT_ARGS+=(--num-steps-per-rollout "${NUM_STEPS_PER_ROLLOUT}")',
            launcher_source,
        )

    def test_safactory_v2_keeps_optimizer_state_off_cpu(self):
        env_source = Path(__file__).with_name("env.safactory_v2.sh").read_text()
        source_line = 'source "${SCRIPT_DIR}/env.rjob.sh"'
        override_line = "export OPTIMIZER_CPU_OFFLOAD=false"
        self.assertIn(override_line, env_source)
        self.assertGreater(env_source.index(override_line), env_source.index(source_line))

    def test_safactory_v2_uses_the_image_qwen_model_plugin(self):
        prepare_source = Path(__file__).with_name(
            "prepare_safactory_v2_training.sh"
        ).read_text()
        self.assertNotIn("qwen35_h200_spec", prepare_source)
        self.assertNotIn("qwen_gdn_backend.py", prepare_source)
        self.assertNotIn("install -m 0644", prepare_source)
        self.assertIn(
            "from slime_plugins.models.qwen3_5 import get_qwen3_5_spec",
            prepare_source,
        )
        self.assertIn('version("transformer-engine") == "2.18.0"', prepare_source)

    def test_safactory_v2_ray_threshold_fits_512_gib_actor_nodes(self):
        entrypoint_source = Path(__file__).with_name(
            "rjob_entrypoint.safactory_v2.sh"
        ).read_text()
        self.assertIn(
            'RAY_memory_usage_threshold="${CODING_AGENT_RAY_MEMORY_USAGE_THRESHOLD:-0.99}"',
            entrypoint_source,
        )
        self.assertIn(
            'RAY_memory_monitor_refresh_ms="${CODING_AGENT_RAY_MEMORY_MONITOR_REFRESH_MS:-0}"',
            entrypoint_source,
        )


class CheckpointTests(unittest.TestCase):
    def test_slime_v040_uses_native_main_lifecycle(self):
        events = []
        args = SimpleNamespace(
            release_train=False,
            save_interval=50,
            num_steps_per_rollout=1,
            save=str(DATA_ROOT / "validation-v040/checkpoints"),
            use_critic=False,
            save_hf=None,
            num_rollout=100,
        )
        restore_plan = object()

        def parse_args(*, return_restore_plan=False):
            self.assertTrue(return_restore_plan)
            return args, restore_plan

        native = SimpleNamespace(
            train=v040_train,
            parse_args=parse_args,
            configure_logger=lambda: events.append("configure_logger"),
            main=lambda parsed_args, parsed_plan: events.append(
                ("main", parsed_args, parsed_plan)
            ),
            should_run_periodic_action=lambda *unused: True,
        )
        with patch.object(entrypoint, "configure_rollout_ray_env"), patch.dict(
            sys.modules, {"train": native}
        ):
            entrypoint.main()

        self.assertEqual(
            events,
            ["configure_logger", ("main", args, restore_plan)],
        )

    def test_newer_slime_without_release_train_flag_is_supported(self):
        entrypoint.validate_checkpoint_args(
            SimpleNamespace(save_interval=50, num_steps_per_rollout=1)
        )
        with self.assertRaises(ValueError):
            entrypoint.validate_checkpoint_args(
                SimpleNamespace(
                    save_interval=50, num_steps_per_rollout=1, release_train=True
                )
            )

    def test_real_native_loop_saves_only_at_50_and_100(self):
        # Execute the actual native loop without GPU services; verify where its
        # save calls land relative to completed optimizer updates, including an
        # epoch every seven rollouts and a final rollout at step 125.
        source = REPO.parent / "slime/train.py"
        tree = ast.parse(source.read_text())
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "train"]
        native = ModuleType("train")
        updates, saves, evaluations = [], [], []

        def remote(fn):
            return SimpleNamespace(remote=fn)

        manager = SimpleNamespace(
            generate=remote(lambda i: i),
            eval=remote(lambda i: evaluations.append(i)),
            dispose=remote(lambda: None),
        )
        actor = SimpleNamespace(
            async_train=lambda i, data: updates.append(i),
            save_model=lambda i, **kw: saves.append((len(updates), i)),
            update_weights=lambda: None,
            clear_memory=lambda: None,
        )

        def native_periodic(i, interval, epoch=None, total=None):
            return interval is not None and (
                i == (total or -1) - 1 or (i + 1) % interval == 0
                or (epoch is not None and (i + 1) % epoch == 0)
            )

        args = SimpleNamespace(
            release_train=False, save_interval=50, num_steps_per_rollout=1,
            save=str(DATA_ROOT / "validation/checkpoints"), use_critic=False,
            num_rollout=125, start_rollout_id=0, eval_interval=20,
            skip_eval_before_train=False, offload_rollout=False,
            offload_train=False, check_weight_update_equal=False,
            rollout_global_dataset=False,
        )
        native.__dict__.update(
            parse_args=lambda: args,
            ray=SimpleNamespace(get=lambda value: value),
            configure_logger=lambda: None, init_tracking=lambda a: None,
            finish_tracking=lambda a: None,
            create_placement_groups=lambda a: {"rollout": None},
            create_rollout_manager=lambda *a: (manager, 7),
            create_training_models=lambda *a: (actor, None),
            should_run_periodic_action=native_periodic,
        )
        exec(compile(tree, str(source), "exec"), native.__dict__)
        with patch.object(entrypoint, "configure_rollout_ray_env"), patch.dict(sys.modules, {"train": native}):
            entrypoint.main()
        self.assertEqual(saves, [(50, 49), (100, 99)])
        self.assertEqual(len(updates), 125)
        self.assertEqual(evaluations, [0] + [i for i in range(125) if (i + 1) % 7 == 0 or (i + 1) % 20 == 0])

    def test_accepts_requested_model_directory(self):
        self.assertEqual(entrypoint.check_data_path(DATA_ROOT / "runs/test/checkpoints"),
                         (DATA_ROOT / "runs/test/checkpoints").resolve())

    def test_rejects_other_disks_personal_mount_and_missing_mount(self):
        for path in ["/root/ckpt", "/leishanzhe/ckpt", "/mnt/shared-storage-user/leishanzhe/ckpt",
                     str(entrypoint.DATA_MOUNT / "leishanzhe/ckpt"),
                     "/mnt/shared-storage-gpfs2/trustcyberdata/private/ckpt"]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                entrypoint.check_data_path(path)
        with patch.object(entrypoint.os.path, "ismount", return_value=False), self.assertRaises(ValueError):
            entrypoint.check_data_path(DATA_ROOT / "checkpoints")


class HiddenTestTests(unittest.TestCase):
    def test_hidden_tests_override_agent_tampering_and_reject_wrong_solution(self):
        spec = importlib.util.spec_from_file_location(
            "mimo_test_parser", REPO / "env/coding_agent/task_materializer.py"
        )
        parser = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = parser
        spec.loader.exec_module(parser)
        DATA_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="validation-", dir=DATA_ROOT) as directory:
            work = Path(directory)

            def git(*args):
                return subprocess.run(["git", *args], cwd=work, check=True, capture_output=True, text=True).stdout

            git("init", "-q")
            (work / "value").write_text("0\n")
            (work / "test.sh").write_text('test "$(cat value)" = 0\n')
            git("add", ".")
            git("-c", "user.name=Slime validation", "-c", "user.email=validation@localhost", "commit", "-qm", "fixture")
            (work / "test.sh").write_text('test "$(cat value)" = 42\n')
            hidden_patch = git("diff")
            task = SimpleNamespace(workdir=str(work), test_patch=hidden_patch, test_command="bash test.sh")
            script = parser._evaluation_script(task).replace("/tmp/mimo-tests.patch", str(work / "hidden.patch"))
            for value, expected in [("0\n", 1), ("42\n", 0)]:
                (work / "value").write_text(value)
                (work / "test.sh").write_text("exit 0\n")
                result = subprocess.run(["bash", "-c", script], cwd=work, capture_output=True, text=True)
                self.assertEqual(result.returncode, expected, result.stderr)
                self.assertEqual((work / "test.sh").read_text(), 'test "$(cat value)" = 42\n')


if __name__ == "__main__":
    unittest.main()
