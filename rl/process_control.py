from __future__ import annotations

import asyncio
import subprocess
from typing import Any


async def stop_process_gracefully(
    process: Any,
    *,
    timeout_s: float,
    force_timeout_s: float = 10.0,
) -> bool:
    """Send SIGTERM and wait, falling back to SIGKILL after the timeout."""
    try:
        process.terminate()
    except ProcessLookupError:
        pass

    try:
        await asyncio.to_thread(process.wait, timeout=max(1.0, timeout_s))
        return True
    except subprocess.TimeoutExpired:
        process.kill()
        await asyncio.to_thread(process.wait, timeout=max(1.0, force_timeout_s))
        return False
