import json
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "rl" / "dev" / "lease_runner.py"


def run_cli(*args: str, timeout: float = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(RUNNER), *args],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )


class LeaseRunnerTests(unittest.TestCase):
    def test_two_tasks_then_stop(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            lease_id = uuid.uuid4().hex
            worker = subprocess.Popen(
                [
                    sys.executable,
                    str(RUNNER),
                    "--root",
                    str(root),
                    "--lease-id",
                    lease_id,
                    "worker",
                    "--ttl-seconds",
                    "60",
                    "--poll-seconds",
                    "0.05",
                    "--reset-ttl",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                self.assertTrue(self._wait_alive(root, lease_id))
                first = self._submit(root, lease_id, [sys.executable, "-c", "print('one')"])
                second = self._submit(root, lease_id, [sys.executable, "-c", "print('two')"])
                first_result = self._wait(root, lease_id, first)
                second_result = self._wait(root, lease_id, second)
                self.assertEqual(first_result["returncode"], 0)
                self.assertEqual(second_result["returncode"], 0)
                self.assertIn("one", Path(first_result["stdout_path"]).read_text(encoding="utf-8"))
                self.assertIn("two", Path(second_result["stdout_path"]).read_text(encoding="utf-8"))
                stopped = run_cli("--root", str(root), "--lease-id", lease_id, "stop")
                self.assertEqual(stopped.returncode, 0)
                self.assertEqual(worker.wait(timeout=10), 0)
            finally:
                self._finish(worker)

    def test_expired_lease_does_not_start_a_new_task(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            lease_id = uuid.uuid4().hex
            worker = subprocess.Popen(
                [
                    sys.executable,
                    str(RUNNER),
                    "--root",
                    str(root),
                    "--lease-id",
                    lease_id,
                    "worker",
                    "--ttl-seconds",
                    "0.4",
                    "--poll-seconds",
                    "0.05",
                    "--reset-ttl",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                self.assertEqual(worker.wait(timeout=10), 0)
            finally:
                self._finish(worker)
            submitted = run_cli(
                "--root",
                str(root),
                "--lease-id",
                lease_id,
                "submit",
                "--",
                sys.executable,
                "-c",
                "print('late')",
            )
            self.assertEqual(submitted.returncode, 0)
            inbox = list((root / lease_id / "inbox").glob("*.json"))
            self.assertEqual(len(inbox), 1)
            waited = run_cli(
                "--root",
                str(root),
                "--lease-id",
                lease_id,
                "wait",
                "--task-id",
                submitted.stdout.strip(),
                "--timeout-s",
                "1",
                "--stale-seconds",
                "0.2",
            )
            self.assertEqual(waited.returncode, 2)

    def test_task_timeout_and_second_worker_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            lease_id = uuid.uuid4().hex
            worker = subprocess.Popen(
                [
                    sys.executable,
                    str(RUNNER),
                    "--root",
                    str(root),
                    "--lease-id",
                    lease_id,
                    "worker",
                    "--ttl-seconds",
                    "30",
                    "--poll-seconds",
                    "0.05",
                    "--reset-ttl",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                self.assertTrue(self._wait_alive(root, lease_id))
                duplicate = run_cli(
                    "--root",
                    str(root),
                    "--lease-id",
                    lease_id,
                    "worker",
                    "--ttl-seconds",
                    "30",
                )
                self.assertEqual(duplicate.returncode, 1)
                script = "import time; time.sleep(30)"
                task_id = self._submit(
                    root,
                    lease_id,
                    [sys.executable, "-c", script],
                    timeout_s=0.3,
                )
                completed = run_cli(
                    "--root",
                    str(root),
                    "--lease-id",
                    lease_id,
                    "wait",
                    "--task-id",
                    task_id,
                    "--timeout-s",
                    "10",
                )
                self.assertEqual(completed.returncode, 1, completed.stderr + completed.stdout)
                result = json.loads(completed.stdout)
                self.assertEqual(result["error"], "timeout")
                self.assertNotEqual(result["returncode"], 0)
            finally:
                self._finish(worker)

    def _finish(self, worker: subprocess.Popen[str]) -> None:
        if worker.poll() is None:
            worker.terminate()
            try:
                worker.wait(timeout=10)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait(timeout=5)
        if worker.stdout is not None:
            worker.stdout.close()
        if worker.stderr is not None:
            worker.stderr.close()

    def _wait_alive(self, root: Path, lease_id: str) -> bool:
        deadline = time.time() + 5
        while time.time() < deadline:
            completed = run_cli("--root", str(root), "--lease-id", lease_id, "status")
            if completed.returncode == 0:
                payload = json.loads(completed.stdout)
                if payload["alive"]:
                    return True
            time.sleep(0.05)
        return False

    def _submit(
        self,
        root: Path,
        lease_id: str,
        argv: list[str],
        timeout_s: float | None = None,
    ) -> str:
        command = [
            "--root",
            str(root),
            "--lease-id",
            lease_id,
            "submit",
            "--cwd",
            str(root),
        ]
        if timeout_s is not None:
            command.extend(["--timeout-s", str(timeout_s)])
        command.append("--")
        command.extend(argv)
        completed = run_cli(*command)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        return completed.stdout.strip()

    def _wait(self, root: Path, lease_id: str, task_id: str) -> dict:
        completed = run_cli(
            "--root",
            str(root),
            "--lease-id",
            lease_id,
            "wait",
            "--task-id",
            task_id,
            "--timeout-s",
            "10",
        )
        self.assertEqual(completed.returncode, 0, completed.stderr + completed.stdout)
        return json.loads(completed.stdout)


if __name__ == "__main__":
    unittest.main()
