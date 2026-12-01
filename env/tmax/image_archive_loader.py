#!/usr/bin/env python3
"""Validate and load offline image archives into nested Docker."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


LOAD_TIMEOUT_S = 1800
INSPECT_TIMEOUT_S = 20
PULL_TIMEOUT_S = 900
SAVE_TIMEOUT_S = 1800
_FROM_RE = re.compile(
    r"^\s*FROM\s+(?:--platform=\S+\s+)?(?P<image>\S+)(?:\s+AS\s+(?P<alias>\S+))?\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ImageArchive:
    source: Path
    sha256: str | None
    size_bytes: int | None
    expected_images: tuple[str, ...]


@dataclass(frozen=True)
class RuntimeImageCacheResult:
    image: str
    archive: Path
    status: str


def parse_image_archives(value: Any) -> tuple[ImageArchive, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise TypeError("image_archives must be a list")

    archives: list[ImageArchive] = []
    for index, item in enumerate(value):
        name = f"image_archives[{index}]"
        if not isinstance(item, dict):
            raise TypeError(f"{name} must be an object")
        source = Path(_required_text(item.get("source"), f"{name}.source"))
        if not source.is_absolute():
            raise RuntimeError(f"{name}.source must be absolute")
        if not source.is_file():
            raise RuntimeError(f"{name}.source is not a regular file: {source}")

        raw_size = item.get("size_bytes")
        size_bytes: int | None = None
        if raw_size is not None:
            if isinstance(raw_size, bool) or not isinstance(raw_size, int):
                raise TypeError(f"{name}.size_bytes must be an integer")
            size_bytes = raw_size
            if size_bytes <= 0:
                raise RuntimeError(f"{name}.size_bytes must be positive")
            actual_size = source.stat().st_size
            if actual_size != size_bytes:
                raise RuntimeError(
                    f"image archive size mismatch: {source}; "
                    f"expected={size_bytes} actual={actual_size}"
                )

        raw_sha256 = item.get("sha256")
        sha256: str | None = None
        if raw_sha256 is not None:
            sha256 = _required_text(raw_sha256, f"{name}.sha256").lower()
            if len(sha256) != 64 or any(
                character not in "0123456789abcdef" for character in sha256
            ):
                raise RuntimeError(f"{name}.sha256 must be 64 hex digits")

        raw_images = item.get("expected_images")
        if not isinstance(raw_images, list) or not raw_images:
            raise RuntimeError(f"{name}.expected_images must be a non-empty list")
        expected_images = tuple(
            _required_text(image, f"{name}.expected_images") for image in raw_images
        )
        if len(expected_images) != len(set(expected_images)):
            raise RuntimeError(f"{name}.expected_images contains duplicates")
        archives.append(
            ImageArchive(
                source=source,
                sha256=sha256,
                size_bytes=size_bytes,
                expected_images=expected_images,
            )
        )
    return tuple(archives)


def load_image_archives(
    archives: tuple[ImageArchive, ...], *, env: Mapping[str, str]
) -> None:
    docker_env = dict(env)
    for archive in archives:
        if archive.sha256 is not None:
            actual_sha256 = sha256_file(archive.source)
            if actual_sha256 != archive.sha256:
                raise RuntimeError(
                    f"image archive SHA-256 mismatch: {archive.source}; "
                    f"expected={archive.sha256} actual={actual_sha256}"
                )
        try:
            completed = subprocess.run(
                ["docker", "load", "--input", str(archive.source)],
                env=docker_env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
                timeout=LOAD_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                f"timed out loading image archive after {LOAD_TIMEOUT_S}s: "
                f"{archive.source}"
            ) from error
        if completed.returncode != 0:
            output = str(completed.stdout or "").strip()
            raise RuntimeError(
                f"failed to load image archive {archive.source}: {output[-2000:]}"
            )
        for image in archive.expected_images:
            _inspect_image(image, env=docker_env)


def cache_task_images(
    task_path: Path,
    *,
    cache_dir: Path,
    env: Mapping[str, str],
    session_id: str,
    pull_retries: int = 3,
    wait_timeout_s: float = 1800.0,
    load_only: bool = False,
) -> tuple[RuntimeImageCacheResult, ...]:
    """Load task images from a run-scoped GPFS cache, populating misses."""
    if not cache_dir.is_absolute():
        raise RuntimeError(
            f"runtime image cache directory must be absolute: {cache_dir}"
        )
    _prepare_shared_cache_dir(cache_dir, timeout_s=min(wait_timeout_s, 30.0))
    results = []
    for image in discover_task_images(task_path):
        results.append(
            _ensure_cached_image(
                image,
                cache_dir=cache_dir,
                env=env,
                session_id=session_id,
                pull_retries=max(1, int(pull_retries)),
                wait_timeout_s=max(1.0, float(wait_timeout_s)),
                load_only=load_only,
            )
        )
    return tuple(results)


def _prepare_shared_cache_dir(cache_dir: Path, *, timeout_s: float) -> None:
    """Create a cache directory that remains writable across Sandbox UIDs."""
    deadline = time.monotonic() + max(1.0, timeout_s)
    last_error: OSError | None = None
    while True:
        probe = cache_dir / f".safactory-write-probe-{uuid.uuid4().hex}"
        try:
            cache_dir.mkdir(mode=0o1777, parents=True, exist_ok=True)
            try:
                cache_dir.chmod(0o1777)
            except OSError as error:
                # Another Sandbox UID may own the directory. A real write probe
                # below is authoritative and also covers filesystems without chmod.
                last_error = error
            descriptor = os.open(
                probe,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                0o600,
            )
            os.close(descriptor)
            probe.unlink()
            return
        except OSError as error:
            last_error = error
            try:
                probe.unlink(missing_ok=True)
            except OSError:
                pass
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "runtime image cache must be writable by every Sandbox UID; "
                    f"mount project-default-afs subPath results and use a fresh "
                    f"run directory: {cache_dir}: {last_error}"
                ) from last_error
            time.sleep(0.1)


def discover_task_images(task_path: Path) -> tuple[str, ...]:
    environment_dir = task_path / "environment"
    dockerfiles = sorted(
        path for path in environment_dir.rglob("Dockerfile*") if path.is_file()
    )
    images: list[str] = []
    seen: set[str] = set()
    for dockerfile in dockerfiles:
        aliases: set[str] = set()
        for line in dockerfile.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            match = _FROM_RE.match(line)
            if match is None:
                continue
            image = match.group("image")
            if "$" in image:
                raise RuntimeError(
                    f"runtime image cache cannot resolve variable FROM in {dockerfile}: {image}"
                )
            if (
                image.lower() != "scratch"
                and image.lower() not in aliases
                and image not in seen
            ):
                seen.add(image)
                images.append(image)
            alias = str(match.group("alias") or "").strip().lower()
            if alias:
                aliases.add(alias)
    return tuple(images)


def _ensure_cached_image(
    image: str,
    *,
    cache_dir: Path,
    env: Mapping[str, str],
    session_id: str,
    pull_retries: int,
    wait_timeout_s: float,
    load_only: bool,
) -> RuntimeImageCacheResult:
    key = hashlib.sha256(image.encode("utf-8")).hexdigest()
    archive = cache_dir / f"{key}.tar"
    ready = cache_dir / f"{key}.json"
    lock = cache_dir / f"{key}.lock"
    deadline = time.monotonic() + wait_timeout_s
    # mkdir is atomic across GPFS clients; flock may only serialize one node.
    # Never steal a lock from a potentially live producer. A killed producer
    # leaves a lock until batch cleanup; consumers fail after the bounded wait.
    while True:
        if _cache_entry_ready(archive, ready, image=image):
            _load_cached_image(archive, image=image, env=env)
            _record_cache_event(
                cache_dir,
                session_id=session_id,
                image=image,
                status="hit",
                source="afs-cache",
                archive=archive.name,
            )
            return RuntimeImageCacheResult(image=image, archive=archive, status="hit")
        if load_only:
            _record_cache_event(
                cache_dir,
                session_id=session_id,
                image=image,
                status="missing",
                source="afs-cache",
                error="load_only_enabled",
            )
            raise RuntimeError(f"runtime image archive is not ready: {image}")
        try:
            lock.mkdir()
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"timed out waiting for runtime image cache after {wait_timeout_s:.1f}s: {image}"
                )
            time.sleep(1.0)
            continue
        partial = (
            cache_dir / f".{key}.{_safe_token(session_id)}.{uuid.uuid4().hex}.partial"
        )
        try:
            if _cache_entry_ready(archive, ready, image=image):
                _load_cached_image(archive, image=image, env=env)
                _record_cache_event(
                    cache_dir,
                    session_id=session_id,
                    image=image,
                    status="hit",
                    source="afs-cache",
                    archive=archive.name,
                )
                return RuntimeImageCacheResult(
                    image=image, archive=archive, status="hit"
                )
            archive.unlink(missing_ok=True)
            ready.unlink(missing_ok=True)
            image_was_local = _image_exists(image, env=env)
            if not image_was_local:
                _record_cache_event(
                    cache_dir,
                    session_id=session_id,
                    image=image,
                    status="pull-start",
                    source="registry",
                )
                _pull_image(image, env=env, retries=pull_retries)
            _save_image(image, partial, env=env)
            _make_shared_readable(partial)
            partial.replace(archive)
            _make_shared_readable(archive)
            _write_json_atomic(
                ready,
                {
                    "image": image,
                    "archive": archive.name,
                    "size_bytes": archive.stat().st_size,
                },
            )
            _inspect_image(image, env=env)
            _record_cache_event(
                cache_dir,
                session_id=session_id,
                image=image,
                status="created",
                source="local-image" if image_was_local else "registry-pull",
                archive=archive.name,
            )
            return RuntimeImageCacheResult(
                image=image, archive=archive, status="created"
            )
        finally:
            partial.unlink(missing_ok=True)
            shutil.rmtree(lock)


def _record_cache_event(
    cache_dir: Path,
    *,
    session_id: str,
    image: str,
    status: str,
    source: str,
    archive: str | None = None,
    error: str | None = None,
) -> None:
    """Append an audit event without making logging failures fail a rollout."""
    event: dict[str, Any] = {
        "timestamp": time.time(),
        "session_id": session_id,
        "image": image,
        "status": status,
        "source": source,
    }
    if archive is not None:
        event["archive"] = archive
    if error is not None:
        event["error"] = error
    try:
        with (cache_dir / "cache-events.jsonl").open(
            "a", encoding="utf-8"
        ) as stream:
            stream.write(json.dumps(event, ensure_ascii=True, sort_keys=True) + "\n")
    except OSError:
        pass


def _cache_entry_ready(archive: Path, ready: Path, *, image: str) -> bool:
    if not archive.is_file() or not ready.is_file():
        return False
    try:
        metadata = json.loads(ready.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    try:
        return (
            isinstance(metadata, dict)
            and metadata.get("image") == image
            and isinstance(metadata.get("size_bytes"), int)
            and metadata["size_bytes"] == archive.stat().st_size
            and archive.stat().st_size > 0
        )
    except OSError:
        return False


def _load_cached_image(archive: Path, *, image: str, env: Mapping[str, str]) -> None:
    completed = _run_docker(
        "load",
        "--input",
        str(archive),
        env=env,
        timeout_s=LOAD_TIMEOUT_S,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"failed to load runtime image cache {archive}: {_output_tail(completed)}"
        )
    _inspect_image(image, env=env)


def _pull_image(image: str, *, env: Mapping[str, str], retries: int) -> None:
    last_output = ""
    for attempt in range(1, retries + 1):
        try:
            completed = _run_docker("pull", image, env=env, timeout_s=PULL_TIMEOUT_S)
            if completed.returncode == 0:
                return
            last_output = _output_tail(completed)
        except RuntimeError as error:
            last_output = str(error)
        if attempt < retries:
            time.sleep(min(10.0, float(2 ** (attempt - 1))))
    raise RuntimeError(
        f"failed to pull runtime image after {retries} attempt(s): {image}: {last_output}"
    )


def _save_image(image: str, destination: Path, *, env: Mapping[str, str]) -> None:
    completed = _run_docker(
        "save",
        "--output",
        str(destination),
        image,
        env=env,
        timeout_s=SAVE_TIMEOUT_S,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"failed to save runtime image {image} to {destination}: {_output_tail(completed)}"
        )
    if not destination.is_file() or destination.stat().st_size <= 0:
        raise RuntimeError(f"docker save produced an empty archive: {destination}")


def _run_docker(
    *args: str,
    env: Mapping[str, str],
    timeout_s: float,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["docker", *args],
            env=dict(env),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            f"timed out after {timeout_s:.1f}s running docker {' '.join(args[:2])}"
        ) from error


def _image_exists(image: str, *, env: Mapping[str, str]) -> bool:
    completed = _run_docker(
        "image",
        "inspect",
        image,
        env=env,
        timeout_s=INSPECT_TIMEOUT_S,
    )
    return completed.returncode == 0


def mark_batch_member(cache_dir: Path, member: str, status: str) -> None:
    key = hashlib.sha256(member.encode()).hexdigest()
    _write_json_atomic(cache_dir / "members" / f"{key}.json", {"status": status})


def wait_for_batch_images(
    cache_dir: Path, *, member: str, members: list[str], timeout_s: float
) -> None:
    """Release rollout only after every fixed-batch member prepared or failed."""
    if member not in members or not members:
        raise RuntimeError("invalid runtime image batch membership")
    mark_batch_member(cache_dir, member, "ready")
    deadline = time.monotonic() + timeout_s
    paths = [
        cache_dir / "members" / f"{hashlib.sha256(item.encode()).hexdigest()}.json"
        for item in members
    ]
    while not all(path.is_file() for path in paths):
        if time.monotonic() >= deadline:
            raise RuntimeError("timed out waiting for fixed image batch preparation")
        time.sleep(1)


def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(dict(value), ensure_ascii=True, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _make_shared_readable(temporary)
        temporary.replace(path)
        _make_shared_readable(path)
    finally:
        temporary.unlink(missing_ok=True)


def _make_shared_readable(path: Path) -> None:
    """Publish cache artifacts so Sandbox processes with other UIDs can read them."""
    path.chmod(0o644)


def _safe_token(value: str) -> str:
    token = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value or "")).strip("-.")
    return token[:48] or "session"


def _output_tail(completed: subprocess.CompletedProcess[str]) -> str:
    return str(completed.stdout or "").strip()[-2000:]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _inspect_image(image: str, *, env: Mapping[str, str]) -> None:
    completed = subprocess.run(
        ["docker", "image", "inspect", image],
        env=dict(env),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
        timeout=INSPECT_TIMEOUT_S,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stdout.strip() or "docker command failed")


def _required_text(value: Any, name: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise RuntimeError(f"SimulationStartRequest missing {name}")
    return text
