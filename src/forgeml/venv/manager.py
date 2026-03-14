"""Virtual environment creation and dependency installation."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from urllib.parse import unquote

import yaml

from forgeml.utils.platform import detect_os
from forgeml.utils.subprocess import safe_run


def _detect_driver_cuda_version() -> str | None:
    """Parse ``nvidia-smi`` output for the driver-level CUDA version.

    Returns:
        Version string like ``"13.0"`` or ``None`` if unavailable.
    """
    import subprocess

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return None

    try:
        result = subprocess.run(
            [nvidia_smi],
            shell=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            return None

        for line in result.stdout.splitlines():
            if "CUDA Version:" in line:
                idx = line.index("CUDA Version:")
                version_part = line[idx + len("CUDA Version:"):].strip().rstrip("|").strip()
                return version_part
    except (subprocess.TimeoutExpired, OSError):
        pass
    return None


def _detect_cuda_index_url() -> str | None:
    """Detect the system's CUDA version and return the PyTorch index URL.

    Returns:
        URL like ``"https://download.pytorch.org/whl/cu130"`` or ``None``.
    """
    from forgeml.hardware.types import get_pytorch_cuda_slug

    driver_version = _detect_driver_cuda_version()
    if driver_version is None:
        return None

    slug = get_pytorch_cuda_slug(driver_version)
    if slug is None:
        return None

    return f"https://download.pytorch.org/whl/{slug}"


def is_uv_available() -> bool:
    """Check if ``uv`` is available on PATH."""
    return shutil.which("uv") is not None


def _venv_python(venv_dir: Path) -> str:
    """Return the path to the Python interpreter inside a venv."""
    if detect_os() == "windows":
        return str(venv_dir / "Scripts" / "python.exe")
    return str(venv_dir / "bin" / "python")


def _get_forgeml_source() -> Path | None:
    """Return the repo root if forgeml is an editable install, else ``None``.

    Reads ``direct_url.json`` (PEP 610) from the installed distribution
    metadata.  If the install is editable, the ``file://`` URL is
    converted to a local path and returned.
    """
    from importlib.metadata import PackageNotFoundError, distribution

    try:
        dist = distribution("forgeml")
    except PackageNotFoundError:
        return None

    direct_url = dist.read_text("direct_url.json")
    if direct_url is None:
        return None

    try:
        data = json.loads(direct_url)
    except json.JSONDecodeError:
        return None

    if not data.get("dir_info", {}).get("editable"):
        return None

    url = data.get("url", "")
    if not url.startswith("file:///"):
        return None

    # Convert file:// URL to a local path
    if detect_os() == "windows":
        # file:///C:/path  ->  C:/path
        path_str = unquote(url[8:])
    else:
        # file:///path  ->  /path
        path_str = unquote(url[7:])

    return Path(path_str)


def _write_project_pyproject(
    project_dir: Path,
    name: str,
    extras: list[str],
) -> None:
    """Write a minimal ``pyproject.toml`` for the scaffolded project.

    When ForgeML is an editable install, a ``[tool.uv.sources]`` section
    is added so ``uv sync`` resolves forgeml from the local checkout.
    """
    extras_spec = ",".join(extras) if extras else "monitoring,torch,trl"

    # Detect CUDA and editable source early — they affect dependencies
    source = _get_forgeml_source()
    cuda_index_url = _detect_cuda_index_url()

    # torch must be a *direct* dependency so [tool.uv.sources] applies to it.
    # When it's only transitive (via forgeml[torch]), uv ignores the source
    # override and resolves CPU-only torch from PyPI.
    deps = [f'"forgeml[{extras_spec}]"']
    if cuda_index_url:
        deps.append('"torch>=2.0"')

    lines = [
        "[project]",
        f'name = "{name}"',
        'version = "0.1.0"',
        'requires-python = ">=3.10"',
        f'dependencies = [{", ".join(deps)}]',
    ]
    source_entries: list[str] = []

    if source is not None:
        source_entries.append(
            f'forgeml = {{ path = "{source.as_posix()}", editable = true }}'
        )
    if cuda_index_url:
        source_entries.append('torch = { index = "pytorch-cuda" }')
        source_entries.append('torchvision = { index = "pytorch-cuda" }')
        source_entries.append('torchaudio = { index = "pytorch-cuda" }')

    if source_entries:
        lines += ["", "[tool.uv.sources]"] + source_entries

    # Add CUDA PyTorch index (explicit = true so only pinned packages use it)
    if cuda_index_url:
        lines += [
            "",
            "[[tool.uv.index]]",
            'name = "pytorch-cuda"',
            f'url = "{cuda_index_url}"',
            "explicit = true",
        ]

    lines.append("")  # trailing newline
    (project_dir / "pyproject.toml").write_text("\n".join(lines), encoding="utf-8")


def detect_extras_from_config(config_path: Path) -> list[str]:
    """Read a forge.yaml and determine which extras are needed.

    Mapping logic:
    - Any ``text/*`` task type -> ``"torch"``
    - Backend hint ``"unsloth"`` -> ``"unsloth"``
    - Backend hint ``"trl"`` or auto-select -> ``"trl"``
    - ``text/embedding`` -> ``"embeddings"``
    - ``vision/classification`` -> ``"vision"``
    - ``vision/object_detection`` -> ``"ultralytics"``
    - ``vision/generation`` -> ``"diffusion"``
    - ``monitoring.tensorboard`` present -> ``"monitoring"``

    Args:
        config_path: Path to ``forge.yaml``.

    Returns:
        Deduplicated list of extra names.
    """
    extras: set[str] = set()

    if not config_path.exists():
        return ["torch", "trl"]

    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    # Task type
    task_type = ""
    task = cfg.get("task", {})
    if isinstance(task, dict):
        task_type = task.get("type", "")
    elif isinstance(task, str):
        task_type = task

    if task_type.startswith("text/"):
        extras.add("torch")

    # Vision task types
    if task_type == "vision/classification":
        extras.add("vision")
    elif task_type == "vision/object_detection":
        extras.add("ultralytics")
    elif task_type == "vision/generation":
        extras.add("diffusion")

    # Audio task types
    if task_type.startswith("audio/"):
        extras.add("audio")

    # Multimodal task types
    if task_type.startswith("multimodal/"):
        extras.add("multimodal")

    # Tabular task types
    if task_type == "tabular/timeseries":
        extras.add("timeseries")
    elif task_type.startswith("tabular/"):
        extras.add("tabular")

    # Embedding task type
    if task_type == "text/embedding":
        extras.add("embeddings")

    # Backend hint
    backend = cfg.get("backend", "")
    if isinstance(backend, dict):
        backend = backend.get("name", "")
    backend = str(backend).lower()

    if backend == "unsloth":
        extras.add("unsloth")
    elif backend in ("xgboost", "lightgbm", "catboost"):
        extras.add(backend)
    else:
        # Default to trl for text tasks
        if task_type.startswith("text/"):
            extras.add("trl")

    # Monitoring
    monitoring = cfg.get("monitoring", {})
    if isinstance(monitoring, dict) and monitoring.get("tensorboard"):
        extras.add("monitoring")

    return sorted(extras)


def setup_project(
    project_dir: Path,
    extras: list[str] | None = None,
) -> Path:
    """Set up the project with a venv and install dependencies.

    Uses ``uv sync`` when available (writes a ``pyproject.toml`` first),
    otherwise falls back to ``python -m venv`` + ``pip install``.

    Args:
        project_dir: Root directory of the ForgeML project.
        extras: Specific extras to install.  If *None*, auto-detect
            from the project's ``forge.yaml``.

    Returns:
        Path to the created ``.venv/`` directory.
    """
    from forgeml.cli.console import info

    config_path = project_dir / "forge.yaml"
    resolved_extras = list(extras) if extras is not None else detect_extras_from_config(config_path)

    # Always include monitoring (pins setuptools<82 in venv)
    if "monitoring" not in resolved_extras:
        resolved_extras.append("monitoring")
    resolved_extras = sorted(set(resolved_extras))

    name = project_dir.name

    # Always write pyproject.toml regardless of package manager
    _write_project_pyproject(project_dir, name, resolved_extras)

    if is_uv_available():
        info("Using uv")
        info(f"Installing extras: {', '.join(resolved_extras)}")
        safe_run(["uv", "sync"], cwd=str(project_dir), timeout=600, capture=False)
    else:
        info("Using python -m venv + pip")
        venv_dir = project_dir / ".venv"
        safe_run(
            [sys.executable, "-m", "venv", str(venv_dir)],
            cwd=str(project_dir),
        )

        venv_py = _venv_python(venv_dir)
        source = _get_forgeml_source()
        extras_spec = ",".join(resolved_extras)
        info(f"Installing extras: {extras_spec}")

        # Detect CUDA index for pip so it installs GPU-enabled wheels
        cuda_index_url = _detect_cuda_index_url()
        cuda_extra_args: list[str] = []
        if cuda_index_url:
            cuda_extra_args = ["--extra-index-url", cuda_index_url]
            info(f"Using PyTorch CUDA index: {cuda_index_url}")

        if source is not None:
            # Editable install — install from local checkout
            safe_run(
                [venv_py, "-m", "pip", "install", "-e", f"{source}[{extras_spec}]"]
                + cuda_extra_args,
                cwd=str(project_dir),
                timeout=600,
                capture=False,
            )
        else:
            # PyPI install
            safe_run(
                [venv_py, "-m", "pip", "install", f"forgeml[{extras_spec}]"]
                + cuda_extra_args,
                cwd=str(project_dir),
                timeout=600,
                capture=False,
            )

    return project_dir / ".venv"
