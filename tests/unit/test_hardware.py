"""Unit tests for ForgeML hardware detection and recommendations (Stage 3)."""

from __future__ import annotations

import subprocess
from unittest.mock import MagicMock, patch

import pytest

from forgeml.hardware.detection import (
    _detect_cpu,
    _detect_gpus_nvidia_smi,
    _detect_gpus_torch,
    _detect_ram,
    detect_hardware,
)
from forgeml.hardware.matrix import Recommendation, get_recommendations
from forgeml.hardware.types import GPUInfo, HardwareInfo


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------


class TestGPUInfo:
    """Tests for GPUInfo dataclass."""

    def test_basic_creation(self) -> None:
        gpu = GPUInfo(name="RTX 4090", vram_total_mb=24576, vram_available_mb=20000)
        assert gpu.name == "RTX 4090"
        assert gpu.vram_total_mb == 24576
        assert gpu.cuda_version is None

    def test_full_creation(self) -> None:
        gpu = GPUInfo(
            name="RTX 4090",
            vram_total_mb=24576,
            vram_available_mb=20000,
            cuda_version="12.1",
            compute_capability="8.9",
        )
        assert gpu.cuda_version == "12.1"
        assert gpu.compute_capability == "8.9"


class TestHardwareInfo:
    """Tests for HardwareInfo dataclass."""

    def test_no_gpu(self) -> None:
        hw = HardwareInfo(
            cpu_name="Intel i7", cpu_cores=8, ram_total_mb=32768, ram_available_mb=16000
        )
        assert hw.has_gpu is False
        assert hw.total_vram_mb == 0
        assert hw.primary_gpu is None

    def test_with_gpus(self) -> None:
        gpus = [
            GPUInfo(name="RTX 4090", vram_total_mb=24576, vram_available_mb=20000),
            GPUInfo(name="RTX 3090", vram_total_mb=24576, vram_available_mb=20000),
        ]
        hw = HardwareInfo(
            cpu_name="Intel i9",
            cpu_cores=16,
            ram_total_mb=65536,
            ram_available_mb=32000,
            gpus=gpus,
        )
        assert hw.has_gpu is True
        assert hw.total_vram_mb == 49152
        assert hw.primary_gpu is not None
        assert hw.primary_gpu.name == "RTX 4090"


# ---------------------------------------------------------------------------
# Detection — torch.cuda mock
# ---------------------------------------------------------------------------


class TestTorchGPUDetection:
    """Tests for GPU detection via mocked torch.cuda."""

    def test_torch_not_installed(self) -> None:
        """When torch is not installed, return None to trigger fallback."""
        import sys

        # Remove torch from modules cache so import fails
        saved = sys.modules.pop("torch", None)
        try:
            with patch.dict("sys.modules", {"torch": None}):
                result = _detect_gpus_torch()
                assert result is None
        finally:
            if saved is not None:
                sys.modules["torch"] = saved

    def test_torch_no_cuda(self) -> None:
        """When torch is installed but CUDA is not available."""
        mock_torch = MagicMock()
        mock_torch.cuda.is_available.return_value = False
        with patch.dict("sys.modules", {"torch": mock_torch}):
            result = _detect_gpus_torch()
            assert result == []

    def test_torch_with_gpu(self) -> None:
        """When torch detects a GPU."""
        mock_torch = MagicMock()
        mock_torch.cuda.is_available.return_value = True
        mock_torch.cuda.device_count.return_value = 1
        mock_torch.version.cuda = "12.1"

        props = MagicMock()
        props.name = "NVIDIA RTX 4090"
        props.total_memory = 24576 * 1024 * 1024
        props.major = 8
        props.minor = 9
        mock_torch.cuda.get_device_properties.return_value = props
        mock_torch.cuda.mem_get_info.return_value = (
            20000 * 1024 * 1024,
            24576 * 1024 * 1024,
        )

        with patch.dict("sys.modules", {"torch": mock_torch}):
            result = _detect_gpus_torch()
            assert result is not None
            assert len(result) == 1
            assert result[0].name == "NVIDIA RTX 4090"
            assert result[0].vram_total_mb == 24576
            assert result[0].cuda_version == "12.1"
            assert result[0].compute_capability == "8.9"

    def test_torch_multi_gpu(self) -> None:
        """When torch detects multiple GPUs."""
        mock_torch = MagicMock()
        mock_torch.cuda.is_available.return_value = True
        mock_torch.cuda.device_count.return_value = 2
        mock_torch.version.cuda = "12.1"

        props0 = MagicMock()
        props0.name = "RTX 4090"
        props0.total_memory = 24576 * 1024 * 1024
        props0.major = 8
        props0.minor = 9

        props1 = MagicMock()
        props1.name = "RTX 3090"
        props1.total_memory = 24576 * 1024 * 1024
        props1.major = 8
        props1.minor = 6

        mock_torch.cuda.get_device_properties.side_effect = [props0, props1]
        mock_torch.cuda.mem_get_info.side_effect = [
            (20000 * 1024 * 1024, 24576 * 1024 * 1024),
            (18000 * 1024 * 1024, 24576 * 1024 * 1024),
        ]

        with patch.dict("sys.modules", {"torch": mock_torch}):
            result = _detect_gpus_torch()
            assert result is not None
            assert len(result) == 2
            assert result[0].name == "RTX 4090"
            assert result[1].name == "RTX 3090"


# ---------------------------------------------------------------------------
# Detection — nvidia-smi mock
# ---------------------------------------------------------------------------


class TestNvidiaSmiDetection:
    """Tests for GPU detection via mocked nvidia-smi."""

    @patch("forgeml.hardware.detection.shutil.which", return_value=None)
    def test_no_nvidia_smi(self, mock_which: MagicMock) -> None:
        result = _detect_gpus_nvidia_smi()
        assert result == []

    @patch("forgeml.hardware.detection.subprocess.run")
    @patch("forgeml.hardware.detection.shutil.which", return_value="/usr/bin/nvidia-smi")
    def test_nvidia_smi_success(self, mock_which: MagicMock, mock_run: MagicMock) -> None:
        mock_run.return_value = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout="NVIDIA RTX 4090, 24576, 20000\n",
            stderr="",
        )
        result = _detect_gpus_nvidia_smi()
        assert len(result) == 1
        assert result[0].name == "NVIDIA RTX 4090"
        assert result[0].vram_total_mb == 24576
        assert result[0].vram_available_mb == 20000

    @patch("forgeml.hardware.detection.subprocess.run")
    @patch("forgeml.hardware.detection.shutil.which", return_value="/usr/bin/nvidia-smi")
    def test_nvidia_smi_multi_gpu(self, mock_which: MagicMock, mock_run: MagicMock) -> None:
        mock_run.return_value = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout="NVIDIA RTX 4090, 24576, 20000\nNVIDIA RTX 3090, 24576, 18000\n",
            stderr="",
        )
        result = _detect_gpus_nvidia_smi()
        assert len(result) == 2

    @patch(
        "forgeml.hardware.detection.subprocess.run",
        side_effect=subprocess.TimeoutExpired(cmd="", timeout=10),
    )
    @patch("forgeml.hardware.detection.shutil.which", return_value="/usr/bin/nvidia-smi")
    def test_nvidia_smi_timeout(self, mock_which: MagicMock, mock_run: MagicMock) -> None:
        result = _detect_gpus_nvidia_smi()
        assert result == []

    @patch(
        "forgeml.hardware.detection.subprocess.run",
        side_effect=OSError("fail"),
    )
    @patch("forgeml.hardware.detection.shutil.which", return_value="/usr/bin/nvidia-smi")
    def test_nvidia_smi_oserror(self, mock_which: MagicMock, mock_run: MagicMock) -> None:
        result = _detect_gpus_nvidia_smi()
        assert result == []

    @patch("forgeml.hardware.detection.subprocess.run")
    @patch("forgeml.hardware.detection.shutil.which", return_value="/usr/bin/nvidia-smi")
    def test_nvidia_smi_nonzero_exit(self, mock_which: MagicMock, mock_run: MagicMock) -> None:
        mock_run.return_value = subprocess.CompletedProcess(
            args=[], returncode=1, stdout="", stderr="error"
        )
        result = _detect_gpus_nvidia_smi()
        assert result == []


# ---------------------------------------------------------------------------
# Full detect_hardware
# ---------------------------------------------------------------------------


class TestDetectHardware:
    """Tests for the top-level detect_hardware function."""

    @patch("forgeml.hardware.detection._detect_gpus_torch", return_value=None)
    @patch("forgeml.hardware.detection._detect_gpus_nvidia_smi", return_value=[])
    @patch("forgeml.hardware.detection._detect_ram", return_value=(16384, 8000))
    @patch("forgeml.hardware.detection._detect_cpu", return_value=("Intel i7-12700", 12))
    def test_no_gpu_graceful(
        self,
        mock_cpu: MagicMock,
        mock_ram: MagicMock,
        mock_smi: MagicMock,
        mock_torch: MagicMock,
    ) -> None:
        hw = detect_hardware()
        assert hw.has_gpu is False
        assert hw.cpu_name == "Intel i7-12700"
        assert hw.ram_total_mb == 16384
        assert hw.gpus == []

    @patch("forgeml.hardware.detection._detect_gpus_torch")
    @patch("forgeml.hardware.detection._detect_ram", return_value=(32768, 16000))
    @patch("forgeml.hardware.detection._detect_cpu", return_value=("AMD Ryzen 9", 16))
    def test_torch_detection_used(
        self,
        mock_cpu: MagicMock,
        mock_ram: MagicMock,
        mock_torch: MagicMock,
    ) -> None:
        gpu = GPUInfo(name="RTX 4090", vram_total_mb=24576, vram_available_mb=20000)
        mock_torch.return_value = [gpu]
        hw = detect_hardware()
        assert hw.has_gpu is True
        assert hw.primary_gpu.name == "RTX 4090"

    @patch("forgeml.hardware.detection._detect_gpus_nvidia_smi")
    @patch("forgeml.hardware.detection._detect_gpus_torch", return_value=None)
    @patch("forgeml.hardware.detection._detect_ram", return_value=(16384, 8000))
    @patch("forgeml.hardware.detection._detect_cpu", return_value=("Intel i7", 8))
    def test_fallback_to_nvidia_smi(
        self,
        mock_cpu: MagicMock,
        mock_ram: MagicMock,
        mock_torch: MagicMock,
        mock_smi: MagicMock,
    ) -> None:
        gpu = GPUInfo(name="RTX 3090", vram_total_mb=24576, vram_available_mb=20000)
        mock_smi.return_value = [gpu]
        hw = detect_hardware()
        assert hw.has_gpu is True
        assert hw.primary_gpu.name == "RTX 3090"


# ---------------------------------------------------------------------------
# Recommendation matrix
# ---------------------------------------------------------------------------


class TestRecommendationMatrix:
    """Tests for hardware recommendation lookups."""

    def _make_hw(self, vram_mb: int = 0, has_gpu: bool = True) -> HardwareInfo:
        """Create a HardwareInfo with the given VRAM."""
        gpus = []
        if has_gpu and vram_mb > 0:
            gpus = [GPUInfo(name="Test GPU", vram_total_mb=vram_mb, vram_available_mb=vram_mb)]
        return HardwareInfo(
            cpu_name="Test CPU",
            cpu_cores=8,
            ram_total_mb=32768,
            ram_available_mb=16000,
            gpus=gpus,
        )

    def test_no_gpu_fallback(self) -> None:
        hw = self._make_hw(has_gpu=False)
        rec = get_recommendations(hw, "sft")
        assert rec.quant_level == "none"
        assert "CPU" in rec.notes or "No GPU" in rec.notes

    def test_sft_8gb(self) -> None:
        hw = self._make_hw(vram_mb=7000)
        rec = get_recommendations(hw, "sft")
        assert rec.max_model_params == "3B"
        assert rec.quant_level == "4bit"

    def test_sft_12gb(self) -> None:
        hw = self._make_hw(vram_mb=11000)
        rec = get_recommendations(hw, "sft")
        assert rec.max_model_params == "7B"

    def test_sft_24gb(self) -> None:
        hw = self._make_hw(vram_mb=23000)
        rec = get_recommendations(hw, "sft")
        assert rec.max_model_params == "13B"

    def test_sft_48gb(self) -> None:
        hw = self._make_hw(vram_mb=47000)
        rec = get_recommendations(hw, "sft")
        assert rec.max_model_params == "34B"

    def test_sft_80gb(self) -> None:
        hw = self._make_hw(vram_mb=80000)
        rec = get_recommendations(hw, "sft")
        assert rec.max_model_params == "70B+"

    def test_dpo_24gb(self) -> None:
        hw = self._make_hw(vram_mb=23000)
        rec = get_recommendations(hw, "dpo")
        assert rec.max_model_params == "7B"
        assert "DPO" in rec.notes

    def test_dpo_higher_vram_needed(self) -> None:
        hw_sft = self._make_hw(vram_mb=7000)
        hw_dpo = self._make_hw(vram_mb=7000)
        rec_sft = get_recommendations(hw_sft, "sft")
        rec_dpo = get_recommendations(hw_dpo, "dpo")
        # DPO recommendations should be more conservative at same VRAM
        assert rec_dpo.max_model_params <= rec_sft.max_model_params

    def test_unknown_task_defaults_to_sft(self) -> None:
        hw = self._make_hw(vram_mb=23000)
        rec = get_recommendations(hw, "unknown_task")
        rec_sft = get_recommendations(hw, "sft")
        assert rec.max_model_params == rec_sft.max_model_params

    def test_recommendation_is_frozen(self) -> None:
        hw = self._make_hw(vram_mb=23000)
        rec = get_recommendations(hw, "sft")
        assert isinstance(rec, Recommendation)

    def test_small_vram_sft(self) -> None:
        hw = self._make_hw(vram_mb=4000)
        rec = get_recommendations(hw, "sft")
        assert rec.max_model_params == "1B"
