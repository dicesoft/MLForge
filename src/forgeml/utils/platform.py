"""Platform detection utilities (OS, architecture, GPU)."""

from __future__ import annotations

import platform
import shutil
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class PlatformInfo:
    """Detected platform information."""

    os: str  # "windows", "linux", "darwin"
    arch: str  # "x86_64", "arm64", etc.
    gpu_available: bool
    gpu_name: str | None


def detect_os() -> str:
    """Detect the operating system.

    Returns:
        One of "windows", "linux", or "darwin".
    """
    system = platform.system().lower()
    if system == "windows":
        return "windows"
    elif system == "darwin":
        return "darwin"
    else:
        return "linux"


def detect_arch() -> str:
    """Detect the CPU architecture.

    Returns:
        Architecture string (e.g., "x86_64", "arm64").
    """
    machine = platform.machine().lower()
    # Normalize common variants
    if machine in ("amd64", "x86_64"):
        return "x86_64"
    elif machine in ("arm64", "aarch64"):
        return "arm64"
    return machine


def detect_gpu() -> tuple[bool, str | None]:
    """Detect GPU availability without importing torch.

    Uses nvidia-smi as a lightweight probe for NVIDIA GPUs.

    Returns:
        Tuple of (gpu_available, gpu_name or None).
    """
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return False, None

    try:
        result = subprocess.run(
            [nvidia_smi, "--query-gpu=name", "--format=csv,noheader,nounits"],
            shell=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0 and result.stdout.strip():
            gpu_name = result.stdout.strip().splitlines()[0]
            return True, gpu_name
    except (subprocess.TimeoutExpired, OSError):
        pass

    return False, None


def get_platform_info() -> PlatformInfo:
    """Collect full platform information.

    Returns:
        PlatformInfo with OS, architecture, and GPU details.
    """
    gpu_available, gpu_name = detect_gpu()
    return PlatformInfo(
        os=detect_os(),
        arch=detect_arch(),
        gpu_available=gpu_available,
        gpu_name=gpu_name,
    )
