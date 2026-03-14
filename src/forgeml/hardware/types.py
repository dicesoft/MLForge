"""Hardware information dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field

# Known PyTorch CUDA build slugs in descending order.
# Each entry: (major, minor, slug) where slug maps to
# https://download.pytorch.org/whl/<slug>
PYTORCH_CUDA_BUILDS: list[tuple[int, int, str]] = [
    (13, 0, "cu130"),
    (12, 8, "cu128"),
    (12, 6, "cu126"),
    (12, 4, "cu124"),
    (12, 1, "cu121"),
    (11, 8, "cu118"),
]


def get_pytorch_cuda_slug(driver_version: str) -> str | None:
    """Map a CUDA driver version string to the best PyTorch CUDA build slug.

    Picks the highest build slug whose version is <= the driver version.

    Args:
        driver_version: Version string from nvidia-smi, e.g. ``"13.0"``.

    Returns:
        Build slug like ``"cu130"`` or ``None`` if no match.
    """
    try:
        parts = driver_version.strip().split(".")
        drv_major = int(parts[0])
        drv_minor = int(parts[1]) if len(parts) > 1 else 0
    except (ValueError, IndexError):
        return None

    for major, minor, slug in PYTORCH_CUDA_BUILDS:
        if (drv_major, drv_minor) >= (major, minor):
            return slug
    return None


@dataclass(frozen=True)
class GPUInfo:
    """Information about a single GPU."""

    name: str
    vram_total_mb: int
    vram_available_mb: int
    cuda_version: str | None = None
    compute_capability: str | None = None


@dataclass(frozen=True)
class HardwareInfo:
    """Aggregated hardware information for the current machine."""

    cpu_name: str
    cpu_cores: int
    ram_total_mb: int
    ram_available_mb: int
    gpus: list[GPUInfo] = field(default_factory=list)

    @property
    def has_gpu(self) -> bool:
        """Return True if at least one GPU is detected."""
        return len(self.gpus) > 0

    @property
    def total_vram_mb(self) -> int:
        """Return total VRAM across all GPUs in MB."""
        return sum(g.vram_total_mb for g in self.gpus)

    @property
    def primary_gpu(self) -> GPUInfo | None:
        """Return the first GPU, or None."""
        return self.gpus[0] if self.gpus else None


@dataclass(frozen=True)
class CudaDiagnostic:
    """Result of diagnosing CUDA availability vs. GPU hardware."""

    device: str  # "cuda", "mps", or "cpu"
    gpu_found_by_smi: bool
    torch_cuda_available: bool
    mismatch: bool  # GPU present but no CUDA in torch
    torch_cuda_version: str | None
    driver_cuda_version: str | None
    fix_command: str | None
    message: str
