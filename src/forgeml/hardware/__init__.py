"""ForgeML hardware detection and recommendations."""

from forgeml.hardware.detection import detect_hardware, diagnose_cuda_status
from forgeml.hardware.matrix import get_recommendations
from forgeml.hardware.types import (
    PYTORCH_CUDA_BUILDS,
    CudaDiagnostic,
    GPUInfo,
    HardwareInfo,
    get_pytorch_cuda_slug,
)

__all__ = [
    "CudaDiagnostic",
    "PYTORCH_CUDA_BUILDS",
    "detect_hardware",
    "diagnose_cuda_status",
    "get_pytorch_cuda_slug",
    "get_recommendations",
    "GPUInfo",
    "HardwareInfo",
]
