"""DVC thin wrapper for dataset versioning.

Provides a minimal interface to DVC for initialising, tracking, committing,
and pushing data versions.  All operations use subprocess with argument lists
(never ``shell=True``).
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

from forgeml.exceptions import DataPipelineError

logger = logging.getLogger(__name__)


def _check_dvc_installed() -> str:
    """Return the path to the ``dvc`` executable, or raise.

    Raises:
        DataPipelineError: If DVC is not found on PATH.
    """
    dvc_path = shutil.which("dvc")
    if dvc_path is None:
        raise DataPipelineError(
            "DVC is not installed or not on PATH. Install with: pip install 'forgeml[dvc]'"
        )
    return dvc_path


def _run_dvc(args: list[str], cwd: str | Path | None = None) -> subprocess.CompletedProcess[str]:
    """Execute a DVC command safely via subprocess.

    Args:
        args: DVC sub-command and arguments (without leading ``dvc``).
        cwd: Working directory for the command.

    Returns:
        CompletedProcess result.

    Raises:
        DataPipelineError: On non-zero exit code.
    """
    dvc_path = _check_dvc_installed()
    cmd = [dvc_path, *args]
    logger.debug("Running DVC: %s", cmd)

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=str(cwd) if cwd else None,
        )
    except FileNotFoundError as exc:
        raise DataPipelineError(f"Failed to run DVC: {exc}") from exc

    if result.returncode != 0:
        stderr = result.stderr.strip()
        raise DataPipelineError(f"DVC command failed (exit {result.returncode}): {stderr}")

    return result


def init(project_dir: str | Path) -> dict[str, Any]:
    """Initialise DVC in the given project directory.

    Args:
        project_dir: Path to the project root.

    Returns:
        Dict with ``status`` and ``message`` keys.
    """
    project_dir = Path(project_dir)
    result = _run_dvc(["init"], cwd=project_dir)
    return {
        "status": "ok",
        "message": result.stdout.strip() or "DVC initialised.",
    }


def add(paths: list[str], project_dir: str | Path) -> dict[str, Any]:
    """Track files or directories with DVC.

    Args:
        paths: List of file/directory paths relative to project_dir.
        project_dir: Project root.

    Returns:
        Dict with ``status`` and tracked ``paths``.
    """
    project_dir = Path(project_dir)
    for p in paths:
        _run_dvc(["add", p], cwd=project_dir)
    return {
        "status": "ok",
        "paths": paths,
    }


def commit(message: str, project_dir: str | Path) -> dict[str, Any]:
    """Create a DVC commit (git commit of .dvc files).

    This stages all ``.dvc`` files and ``dvc.lock`` then creates a git commit.

    Args:
        message: Commit message.
        project_dir: Project root.

    Returns:
        Dict with ``status`` and ``message``.
    """
    project_dir = Path(project_dir)

    # Stage DVC tracking files with git
    git_path = shutil.which("git")
    if git_path is None:
        raise DataPipelineError("git is not installed or not on PATH.")

    # Stage .dvc files and .gitignore changes
    subprocess.run(
        [git_path, "add", "*.dvc", ".gitignore"],
        capture_output=True,
        text=True,
        cwd=str(project_dir),
    )

    # Also stage dvc.lock if present
    lock_file = project_dir / "dvc.lock"
    if lock_file.exists():
        subprocess.run(
            [git_path, "add", "dvc.lock"],
            capture_output=True,
            text=True,
            cwd=str(project_dir),
        )

    result = subprocess.run(
        [git_path, "commit", "-m", message],
        capture_output=True,
        text=True,
        cwd=str(project_dir),
    )

    if result.returncode != 0:
        stderr = result.stderr.strip()
        if "nothing to commit" in stderr.lower() or "nothing to commit" in result.stdout.lower():
            return {"status": "ok", "message": "Nothing to commit."}
        raise DataPipelineError(f"git commit failed: {stderr}")

    return {
        "status": "ok",
        "message": result.stdout.strip() or f"Committed: {message}",
    }


def push(project_dir: str | Path, remote: str | None = None) -> dict[str, Any]:
    """Push DVC-tracked data to the configured remote.

    Args:
        project_dir: Project root.
        remote: Optional remote name. Uses default if not specified.

    Returns:
        Dict with ``status`` and ``message``.
    """
    project_dir = Path(project_dir)
    args = ["push"]
    if remote:
        args.extend(["-r", remote])
    result = _run_dvc(args, cwd=project_dir)
    return {
        "status": "ok",
        "message": result.stdout.strip() or "Data pushed to remote.",
    }


def status(project_dir: str | Path) -> dict[str, Any]:
    """Check DVC status in the project.

    Args:
        project_dir: Project root.

    Returns:
        Dict with ``status`` and raw output.
    """
    project_dir = Path(project_dir)
    result = _run_dvc(["status"], cwd=project_dir)
    return {
        "status": "ok",
        "output": result.stdout.strip(),
    }
