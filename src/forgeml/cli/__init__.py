"""ForgeML CLI — Typer application entry point."""


def _auto_activate_venv() -> None:
    """Re-exec under the project venv if we're in a forge project.

    Detects if cwd has both ``forge.yaml`` and ``.venv/``, and if the
    current Python is *not* the venv Python, re-execs the command inside
    the venv.  Skips for the ``init`` subcommand to avoid re-exec during
    project creation.
    """
    import subprocess
    import sys
    from pathlib import Path

    # Skip for init subcommand (avoid re-exec during project creation)
    if "init" in sys.argv[1:2]:
        return

    cwd = Path.cwd()

    # Must have both forge.yaml and .venv/
    if not (cwd / "forge.yaml").exists() or not (cwd / ".venv").is_dir():
        return

    from forgeml.utils.platform import detect_os

    if detect_os() == "windows":
        venv_python = cwd / ".venv" / "Scripts" / "python.exe"
    else:
        venv_python = cwd / ".venv" / "bin" / "python"

    if not venv_python.exists():
        return

    # Already running in the venv?
    try:
        if Path(sys.executable).resolve() == venv_python.resolve():
            return
    except (OSError, ValueError):
        return

    # Re-exec in the venv Python
    try:
        result = subprocess.run([str(venv_python), "-m", "forgeml"] + sys.argv[1:])
        sys.exit(result.returncode)
    except KeyboardInterrupt:
        sys.exit(0)


_auto_activate_venv()

from forgeml.cli.app import create_app  # noqa: E402

app = create_app()

__all__ = ["app"]
