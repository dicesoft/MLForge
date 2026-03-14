"""Hardware detection — GPU, CPU, RAM."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess

from forgeml.hardware.types import CudaDiagnostic, GPUInfo, HardwareInfo, get_pytorch_cuda_slug


def _detect_cpu() -> tuple[str, int]:
    """Detect CPU name and core count.

    Returns:
        Tuple of (cpu_name, core_count).
    """
    cpu_name = platform.processor() or "Unknown CPU"
    cpu_cores = os.cpu_count() or 1
    return cpu_name, cpu_cores


def _detect_ram() -> tuple[int, int]:
    """Detect total and available RAM in MB.

    Returns:
        Tuple of (total_mb, available_mb). Returns (0, 0) on failure.
    """
    try:
        import psutil

        mem = psutil.virtual_memory()
        return int(mem.total / (1024 * 1024)), int(mem.available / (1024 * 1024))
    except ImportError:
        pass

    # Fallback: try platform-specific methods
    system = platform.system().lower()
    if system == "linux":
        return _detect_ram_linux()
    elif system == "windows":
        return _detect_ram_windows()
    return 0, 0


def _detect_ram_linux() -> tuple[int, int]:
    """Parse /proc/meminfo on Linux."""
    try:
        with open("/proc/meminfo") as f:
            info: dict[str, int] = {}
            for line in f:
                parts = line.split()
                if parts[0] in ("MemTotal:", "MemAvailable:"):
                    info[parts[0].rstrip(":")] = int(parts[1]) // 1024  # kB -> MB
            return info.get("MemTotal", 0), info.get("MemAvailable", 0)
    except OSError:
        return 0, 0


def _detect_ram_windows() -> tuple[int, int]:
    """Use wmic or powershell on Windows."""
    try:
        result = subprocess.run(
            ["wmic", "OS", "get", "TotalVisibleMemorySize,FreePhysicalMemory", "/value"],
            shell=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            values: dict[str, int] = {}
            for line in result.stdout.strip().splitlines():
                if "=" in line:
                    key, val = line.strip().split("=", 1)
                    if val.strip().isdigit():
                        values[key.strip()] = int(val.strip()) // 1024  # kB -> MB
            total = values.get("TotalVisibleMemorySize", 0)
            free = values.get("FreePhysicalMemory", 0)
            return total, free
    except (subprocess.TimeoutExpired, OSError):
        pass
    return 0, 0


def _detect_gpus_torch() -> list[GPUInfo] | None:
    """Detect GPUs using torch.cuda (lazy import).

    Returns:
        List of GPUInfo or None if torch is not available.
    """
    try:
        import torch
    except ImportError:
        return None

    if not torch.cuda.is_available():
        return []

    gpus: list[GPUInfo] = []
    cuda_version = getattr(torch.version, "cuda", None)

    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        # Attribute renamed from total_mem to total_memory in newer PyTorch
        total_bytes = getattr(props, "total_memory", None) or getattr(props, "total_mem", 0)
        total_mb = total_bytes // (1024 * 1024)
        # Get available VRAM
        try:
            free, _total = torch.cuda.mem_get_info(i)
            available_mb = free // (1024 * 1024)
        except Exception:
            available_mb = total_mb

        compute = f"{props.major}.{props.minor}"
        gpus.append(
            GPUInfo(
                name=props.name,
                vram_total_mb=total_mb,
                vram_available_mb=available_mb,
                cuda_version=cuda_version,
                compute_capability=compute,
            )
        )

    return gpus


def _detect_gpus_nvidia_smi() -> list[GPUInfo]:
    """Fallback GPU detection via nvidia-smi.

    Returns:
        List of GPUInfo (may be empty).
    """
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return []

    try:
        result = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            shell=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            return []

        gpus: list[GPUInfo] = []
        for line in result.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                name = parts[0]
                try:
                    total_mb = int(parts[1])
                    available_mb = int(parts[2])
                except ValueError:
                    continue
                gpus.append(
                    GPUInfo(
                        name=name,
                        vram_total_mb=total_mb,
                        vram_available_mb=available_mb,
                    )
                )
        return gpus

    except (subprocess.TimeoutExpired, OSError):
        return []


def detect_hardware() -> HardwareInfo:
    """Detect all hardware: CPU, RAM, GPUs.

    Tries torch.cuda first for detailed GPU info, falls back to nvidia-smi.
    Handles missing GPU gracefully.

    Returns:
        HardwareInfo with detected hardware details.
    """
    cpu_name, cpu_cores = _detect_cpu()
    ram_total, ram_available = _detect_ram()

    # Try torch first for richer GPU info
    gpus = _detect_gpus_torch()
    if gpus is None:
        # torch not installed, fallback to nvidia-smi
        gpus = _detect_gpus_nvidia_smi()

    return HardwareInfo(
        cpu_name=cpu_name,
        cpu_cores=cpu_cores,
        ram_total_mb=ram_total,
        ram_available_mb=ram_available,
        gpus=gpus,
    )


def _detect_driver_cuda_version() -> str | None:
    """Parse ``nvidia-smi`` output for the driver-level CUDA version.

    Returns:
        Version string like ``"13.0"`` or ``None`` if unavailable.
    """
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
                # e.g. "| NVIDIA-SMI 576.80    Driver Version: 576.80    CUDA Version: 13.0  |"
                idx = line.index("CUDA Version:")
                version_part = line[idx + len("CUDA Version:") :].strip().rstrip("|").strip()
                return version_part
    except (subprocess.TimeoutExpired, OSError):
        pass
    return None


def _suggest_torch_install(driver_cuda_version: str | None) -> str | None:
    """Build a pip install command for CUDA-enabled PyTorch.

    Args:
        driver_cuda_version: CUDA version from nvidia-smi (e.g. ``"13.0"``).

    Returns:
        Install command string, or ``None`` if version can't be mapped.
    """
    if driver_cuda_version is None:
        return None
    slug = get_pytorch_cuda_slug(driver_cuda_version)
    if slug is None:
        return None
    return f"pip install torch --index-url https://download.pytorch.org/whl/{slug}"


def diagnose_cuda_status() -> CudaDiagnostic:
    """Check for mismatch between GPU hardware and PyTorch CUDA capability.

    Detects scenarios where an NVIDIA GPU is physically present but
    ``torch.cuda.is_available()`` returns ``False`` (CPU-only PyTorch).

    Returns:
        CudaDiagnostic with device, mismatch flag, and actionable message.
    """
    # Check physical GPU via nvidia-smi
    gpu_found = False
    gpu_name = ""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is not None:
        try:
            result = subprocess.run(
                [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
                shell=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0 and result.stdout.strip():
                gpu_found = True
                gpu_name = result.stdout.strip().splitlines()[0].strip()
        except (subprocess.TimeoutExpired, OSError):
            pass

    driver_cuda = _detect_driver_cuda_version()

    # Check torch CUDA
    torch_cuda_available = False
    torch_cuda_version = None
    try:
        import torch

        torch_cuda_available = torch.cuda.is_available()
        torch_cuda_version = getattr(torch.version, "cuda", None)
    except ImportError:
        pass

    # Check MPS (Apple Silicon)
    mps_available = False
    try:
        import torch

        mps_available = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    except ImportError:
        pass

    # Determine device and mismatch
    if torch_cuda_available:
        return CudaDiagnostic(
            device="cuda",
            gpu_found_by_smi=gpu_found,
            torch_cuda_available=True,
            mismatch=False,
            torch_cuda_version=torch_cuda_version,
            driver_cuda_version=driver_cuda,
            fix_command=None,
            message=f"CUDA {torch_cuda_version or 'available'}",
        )

    if mps_available:
        return CudaDiagnostic(
            device="mps",
            gpu_found_by_smi=False,
            torch_cuda_available=False,
            mismatch=False,
            torch_cuda_version=None,
            driver_cuda_version=None,
            fix_command=None,
            message="Apple MPS",
        )

    mismatch = gpu_found and not torch_cuda_available
    fix_cmd = _suggest_torch_install(driver_cuda) if mismatch else None

    if mismatch:
        msg = (
            f"{gpu_name} detected but PyTorch has no CUDA support. "
            f"Install CUDA-enabled PyTorch: {fix_cmd}"
        )
    elif not gpu_found:
        msg = "No GPU detected. Training will use CPU."
    else:
        msg = "CPU mode."

    return CudaDiagnostic(
        device="cpu",
        gpu_found_by_smi=gpu_found,
        torch_cuda_available=False,
        mismatch=mismatch,
        torch_cuda_version=None,
        driver_cuda_version=driver_cuda,
        fix_command=fix_cmd,
        message=msg,
    )
