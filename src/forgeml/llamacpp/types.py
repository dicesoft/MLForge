"""llama.cpp types — quantization types, build config, and result dataclasses."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class QuantType(Enum):
    """GGUF quantization types with description and approximate size ratio.

    The size ratio is relative to the original F32 model size.
    """

    Q4_0 = ("q4_0", "4-bit quantization (round-to-nearest)", 0.125)
    Q4_1 = ("q4_1", "4-bit quantization with delta adjustments", 0.140)
    Q5_0 = ("q5_0", "5-bit quantization (round-to-nearest)", 0.156)
    Q5_1 = ("q5_1", "5-bit quantization with delta adjustments", 0.172)
    Q8_0 = ("q8_0", "8-bit quantization (round-to-nearest)", 0.250)
    Q2_K = ("q2_k", "2-bit quantization (k-quants)", 0.094)
    Q3_K_S = ("q3_k_s", "3-bit quantization small (k-quants)", 0.109)
    Q3_K_M = ("q3_k_m", "3-bit quantization medium (k-quants)", 0.117)
    Q3_K_L = ("q3_k_l", "3-bit quantization large (k-quants)", 0.125)
    Q4_K_S = ("q4_k_s", "4-bit quantization small (k-quants)", 0.140)
    Q4_K_M = ("q4_k_m", "4-bit quantization medium (k-quants)", 0.148)
    Q5_K_S = ("q5_k_s", "5-bit quantization small (k-quants)", 0.172)
    Q5_K_M = ("q5_k_m", "5-bit quantization medium (k-quants)", 0.180)
    Q6_K = ("q6_k", "6-bit quantization (k-quants)", 0.203)
    Q8_K = ("q8_k", "8-bit quantization (k-quants)", 0.250)
    F16 = ("f16", "16-bit floating point (half precision)", 0.500)
    BF16 = ("bf16", "Brain floating point 16", 0.500)
    F32 = ("f32", "32-bit floating point (full precision)", 1.000)

    def __init__(self, type_name: str, description: str, size_ratio: float) -> None:
        self.type_name = type_name
        self.description = description
        self.size_ratio = size_ratio

    @classmethod
    def from_string(cls, name: str) -> QuantType:
        """Parse a quantization type from a string (case-insensitive).

        Args:
            name: Quantization type name (e.g., "q4_k_m", "Q4_K_M", "f16").

        Returns:
            The matching QuantType enum member.

        Raises:
            ValueError: If the name doesn't match any known quantization type.
        """
        normalized = name.strip().lower()
        for member in cls:
            if member.type_name == normalized:
                return member
        valid = ", ".join(m.type_name for m in cls)
        raise ValueError(f"Unknown quantization type: '{name}'. Valid types: {valid}")

    @classmethod
    def list_all(cls) -> list[QuantType]:
        """Return all quantization types."""
        return list(cls)


@dataclass(frozen=True)
class LlamaCppBuildConfig:
    """Configuration for a llama.cpp binary build."""

    platform: str  # "windows", "linux", "darwin"
    gpu_backend: str  # "cuda", "metal", "cpu"
    version: str  # GitHub release tag, e.g., "b4000"


@dataclass(frozen=True)
class ConvertResult:
    """Result of a GGUF conversion or quantization operation."""

    output_path: Path
    file_size: int  # bytes
    duration: float  # seconds
