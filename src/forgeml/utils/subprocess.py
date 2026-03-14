"""Safe subprocess execution wrapper."""

from __future__ import annotations

import subprocess
from typing import Any

from forgeml.exceptions import ForgeError


def safe_run(
    cmd: list[str],
    *,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    timeout: int | None = None,
    capture: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess safely, never using shell=True.

    Args:
        cmd: Command as a list of strings (never a shell string).
        cwd: Working directory for the subprocess.
        env: Environment variables for the subprocess.
        timeout: Timeout in seconds.
        capture: Whether to capture stdout/stderr.

    Returns:
        CompletedProcess with stdout/stderr as strings.

    Raises:
        ForgeError: If the command fails, times out, or is not found.
    """
    if not cmd:
        raise ForgeError("Cannot run empty command")

    kwargs: dict[str, Any] = {
        "shell": False,
        "cwd": cwd,
        "env": env,
        "timeout": timeout,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if capture:
        kwargs["stdout"] = subprocess.PIPE
        kwargs["stderr"] = subprocess.PIPE

    try:
        result = subprocess.run(cmd, **kwargs)  # noqa: S603
    except FileNotFoundError as exc:
        raise ForgeError(f"Command not found: {cmd[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise ForgeError(f"Command timed out after {timeout}s: {' '.join(cmd)}") from exc
    except OSError as exc:
        raise ForgeError(f"Failed to run command: {exc}") from exc

    if result.returncode != 0:
        stderr_msg = result.stderr.strip() if capture and result.stderr else ""
        # 3221225781 = 0xC0000135 = Windows STATUS_DLL_NOT_FOUND
        if result.returncode == 3221225781:
            raise ForgeError(
                f"Command failed — missing DLL dependency: {' '.join(cmd)}\n"
                "This usually means CUDA runtime libraries are not found.\n"
                "Try reinstalling with CPU backend: --gpu-backend cpu\n"
                + (f"\n{stderr_msg}" if stderr_msg else "")
            )
        raise ForgeError(
            f"Command failed (exit code {result.returncode}): {' '.join(cmd)}"
            + (f"\n{stderr_msg}" if stderr_msg else "")
        )

    return result
