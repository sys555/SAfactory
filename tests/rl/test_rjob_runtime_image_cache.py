import asyncio
from pathlib import Path
from types import SimpleNamespace

from manager.rjob_episode_runner import RJobEpisodeRunner
from manager.simulation_config import load_agent_start_config


def test_tmax_exp2_config_enables_run_scoped_runtime_cache():
    repo_root = Path(__file__).resolve().parents[2]
    config = load_agent_start_config(
        str(repo_root / "rl/examples/tmax_35b_exp2/tmax_rl_start.rjob.yaml")
    )
    rjob = config["tmax"]["rjob"]

    assert rjob["runtime_image_cache_cleanup"] is True
    assert rjob["runtime_image_cache_pull_retries"] == 3
    assert rjob["runtime_image_cache_dir"].endswith("/image/tmax/runtime")
    assert rjob["runtime_image_cache_batch"] is True
    assert any(
        "gpfs://gpfs2/evobox-share-gpfs2:" in mount for mount in rjob["mount_config"]
    )


def test_runtime_cache_env_is_scoped_to_job_id(tmp_path):
    env, run_dir = RJobEpisodeRunner._runtime_image_cache_env(
        {
            "runtime_image_cache_dir": str(tmp_path),
            "runtime_image_cache_pull_retries": 4,
            "runtime_image_cache_wait_timeout_s": 45,
        },
        SimpleNamespace(job_id="job/unsafe"),
    )

    assert run_dir == tmp_path / "job_unsafe"
    assert env["SAFACTORY_RUNTIME_IMAGE_CACHE_DIR"] == str(run_dir)
    assert env["SAFACTORY_RUNTIME_IMAGE_CACHE_PULL_RETRIES"] == "4"


def test_runner_close_removes_only_recorded_run_directory(tmp_path):
    cache_root = tmp_path / "cache"
    run_dir = cache_root / "job-1"
    sibling = cache_root / "job-2"
    run_dir.mkdir(parents=True)
    sibling.mkdir(parents=True)
    (run_dir / "image.tar").write_bytes(b"archive")

    runner = RJobEpisodeRunner(timeout_s=10)
    runner._runtime_image_cache_dirs.add(run_dir)
    asyncio.run(runner.close())

    assert not run_dir.exists()
    assert sibling.is_dir()


def test_cleanup_retains_active_or_unconfirmed_consumers(tmp_path):
    active, unsafe = tmp_path / "active", tmp_path / "unsafe"
    active.mkdir()
    unsafe.mkdir()
    runner = RJobEpisodeRunner(timeout_s=10)
    runner._runtime_image_cache_dirs.update([active, unsafe])
    runner._active_cache_dirs[active] = 1
    runner._unsafe_cache_dirs.add(unsafe)
    asyncio.run(runner.close())
    assert active.exists() and unsafe.exists()


def test_failed_unsubmitted_member_does_not_overwrite_ready_marker(tmp_path):
    import hashlib
    import json

    runner = RJobEpisodeRunner(timeout_s=10)
    runner._mark_unprepared_member(tmp_path, "failed")
    marker = tmp_path / "members" / f"{hashlib.sha256(b'failed').hexdigest()}.json"
    assert json.loads(marker.read_text())["status"] == "failed"
    marker.write_text('{"status":"ready"}')
    runner._mark_unprepared_member(tmp_path, "failed")
    assert json.loads(marker.read_text())["status"] == "ready"
