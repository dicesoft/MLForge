"""Regression tests for bug fixes: VRAM estimation, GGUF detection,
ONNX import diagnostics, hardware monitor rendering."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Bug 1: VRAM estimation formula
# ---------------------------------------------------------------------------


class TestVRAMEstimation:
    """Ensure estimate_llm_vram_mb returns reasonable numbers."""

    def test_9b_4bit_lora_bs4_reasonable(self) -> None:
        """9B model + 4bit + LoRA + bs=4/seq=2048 should be ~5-10 GB, not 51 GB."""
        from forgeml.backends.base import estimate_llm_vram_mb

        vram = estimate_llm_vram_mb(
            model_name="unsloth/Qwen3.5-9B",
            quantization="4bit",
            batch_size=4,
            max_seq_length=2048,
            lora_enabled=True,
        )
        assert 1000 < vram < 12000, f"Expected 1-12 GB, got {vram} MB"

    def test_9b_4bit_no_lora_higher(self) -> None:
        """Without LoRA the estimate should be higher (full fine-tuning overhead)."""
        from forgeml.backends.base import estimate_llm_vram_mb

        vram_lora = estimate_llm_vram_mb(
            model_name="unsloth/Qwen3.5-9B",
            quantization="4bit",
            batch_size=4,
            max_seq_length=2048,
            lora_enabled=True,
        )
        vram_full = estimate_llm_vram_mb(
            model_name="unsloth/Qwen3.5-9B",
            quantization="4bit",
            batch_size=4,
            max_seq_length=2048,
            lora_enabled=False,
        )
        assert vram_full > vram_lora, "Full fine-tuning should need more VRAM than LoRA"

    def test_7b_no_quant_reasonable(self) -> None:
        """7B model in fp32, no LoRA, bs=1 should be in a reasonable range."""
        from forgeml.backends.base import estimate_llm_vram_mb

        vram = estimate_llm_vram_mb(
            model_name="meta-llama/Llama-2-7b-hf",
            quantization=None,
            batch_size=1,
            max_seq_length=2048,
            lora_enabled=False,
        )
        # 7B fp32 ~ 28GB model + 3x training overhead ≈ ~80GB+ for full
        assert vram > 10000, f"Expected > 10 GB, got {vram} MB"
        assert vram < 200000, f"Expected < 200 GB, got {vram} MB"

    def test_larger_batch_increases_estimate(self) -> None:
        """Larger batch size should increase estimate, but not by the batch factor."""
        from forgeml.backends.base import estimate_llm_vram_mb

        vram_bs1 = estimate_llm_vram_mb(
            model_name="unsloth/Qwen3.5-9B",
            quantization="4bit",
            batch_size=1,
            max_seq_length=2048,
            lora_enabled=True,
        )
        vram_bs4 = estimate_llm_vram_mb(
            model_name="unsloth/Qwen3.5-9B",
            quantization="4bit",
            batch_size=4,
            max_seq_length=2048,
            lora_enabled=True,
        )
        assert vram_bs4 > vram_bs1, "Larger batch should increase VRAM"
        # The ratio should be moderate, not 4x
        assert vram_bs4 < vram_bs1 * 3, "Batch scaling should not be multiplicative"

    def test_dpo_ref_model_factor(self) -> None:
        """DPO (ref_model_factor=2.0) should roughly double the estimate."""
        from forgeml.backends.base import estimate_llm_vram_mb

        vram_sft = estimate_llm_vram_mb(
            model_name="unsloth/Qwen3.5-9B",
            quantization="4bit",
            batch_size=4,
            max_seq_length=2048,
            ref_model_factor=1.0,
            lora_enabled=True,
        )
        vram_dpo = estimate_llm_vram_mb(
            model_name="unsloth/Qwen3.5-9B",
            quantization="4bit",
            batch_size=4,
            max_seq_length=2048,
            ref_model_factor=2.0,
            lora_enabled=True,
        )
        assert vram_dpo > vram_sft * 1.5, "DPO should be significantly more"

    def test_minimum_floor(self) -> None:
        """Result should never be below the 512 MB floor."""
        from forgeml.backends.base import estimate_llm_vram_mb

        vram = estimate_llm_vram_mb(
            model_name="tiny-model",
            quantization="4bit",
            batch_size=1,
            max_seq_length=128,
            lora_enabled=True,
        )
        assert vram >= 512


# ---------------------------------------------------------------------------
# Bug 2: GGUF model name detection
# ---------------------------------------------------------------------------


class TestGGUFModelDetection:
    """Ensure GGUF model names are rejected early."""

    def test_gguf_name_raises(self) -> None:
        from forgeml.backends.base import _check_gguf_model_name
        from forgeml.exceptions import BackendError

        with pytest.raises(BackendError, match="GGUF"):
            _check_gguf_model_name("unsloth/Qwen3.5-9B-GGUF")

    def test_gguf_lowercase_raises(self) -> None:
        from forgeml.backends.base import _check_gguf_model_name
        from forgeml.exceptions import BackendError

        with pytest.raises(BackendError, match="GGUF"):
            _check_gguf_model_name("user/model-gguf")

    def test_normal_name_passes(self) -> None:
        from forgeml.backends.base import _check_gguf_model_name

        # Should NOT raise
        _check_gguf_model_name("unsloth/Qwen3.5-9B")
        _check_gguf_model_name("meta-llama/Llama-2-7b-hf")
        _check_gguf_model_name("BAAI/bge-base-en-v1.5")

    def test_suggestion_strips_gguf_suffix(self) -> None:
        from forgeml.backends.base import _check_gguf_model_name
        from forgeml.exceptions import BackendError

        with pytest.raises(BackendError, match="unsloth/Qwen3.5-9B"):
            _check_gguf_model_name("unsloth/Qwen3.5-9B-GGUF")

    def test_none_and_non_string_safe(self) -> None:
        from forgeml.backends.base import _check_gguf_model_name

        # Should not raise for non-string inputs
        _check_gguf_model_name(None)  # type: ignore[arg-type]
        _check_gguf_model_name(123)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Bug 3: ONNX import error diagnostics
# ---------------------------------------------------------------------------


class TestONNXImportDiagnostics:
    """Ensure helpful error messages when optimum is missing vs. wrong version."""

    def test_export_raises_when_optimum_missing(self, tmp_path: object) -> None:
        """When optimum is not installed at all, error should say 'pip install forgeml[onnx]'."""
        from forgeml.exceptions import ExportError
        from forgeml.export.onnx import ONNXExporter

        exporter = ONNXExporter()

        # Simulate neither optimum nor optimum.exporters being available
        with patch.dict(
            "sys.modules",
            {
                "optimum": None,
                "optimum.exporters": None,
                "optimum.exporters.onnx": None,
            },
        ):
            with pytest.raises(ExportError, match="forgeml\\[onnx\\]"):
                exporter.export(
                    model_path="fake/path",
                    output_path="fake/output",
                )

    def test_export_raises_when_optimum_missing_exporters(self, tmp_path: object) -> None:
        """When optimum is installed but exporters missing, should suggest optimum[exporters]."""
        from forgeml.exceptions import ExportError
        from forgeml.export.onnx import ONNXExporter

        exporter = ONNXExporter()

        mock_optimum = MagicMock()
        # optimum exists but optimum.exporters.onnx does not
        with patch.dict(
            "sys.modules",
            {
                "optimum": mock_optimum,
                "optimum.exporters": None,
                "optimum.exporters.onnx": None,
            },
        ):
            with pytest.raises(ExportError, match="optimum\\[exporters\\]"):
                exporter.export(
                    model_path="fake/path",
                    output_path="fake/output",
                )


# ---------------------------------------------------------------------------
# Bug 6: Hardware monitor renders VRAM even without GPU util
# ---------------------------------------------------------------------------


class TestHardwareMonitorVRAMWithoutGPUUtil:
    """Ensure VRAM is shown even when pynvml is unavailable."""

    def test_panel_shows_vram_without_gpu_util(self) -> None:
        """If VRAM data exists but GPU util is empty, panel should still show GPU row."""
        from rich.panel import Panel

        from forgeml.monitoring.hardware import HardwareMonitorCallback

        cb = HardwareMonitorCallback()
        cb._has_gpu = True
        # GPU util is empty (pynvml unavailable)
        assert len(cb._gpu_util) == 0
        # But VRAM is available
        cb._vram_pct.append(50.0)
        cb._vram_used_gb = 8.0
        cb._vram_total_gb = 16.0
        # CPU data (required to not return None)
        cb._cpu_pct.append(25.0)
        cb._ram_pct.append(30.0)
        cb._cpu_util_val = 25.0
        cb._ram_used_gb = 8.0
        cb._ram_total_gb = 32.0

        panel = cb.get_panel()
        assert isinstance(panel, Panel)
        # Should have 2 rows: GPU (with N/A util) + CPU
        assert panel.renderable.row_count == 2

    def test_panel_shows_na_for_gpu_util(self) -> None:
        """GPU% should show N/A when gpu_util deque is empty."""
        from forgeml.monitoring.hardware import HardwareMonitorCallback

        cb = HardwareMonitorCallback()
        cb._has_gpu = True
        cb._vram_pct.append(50.0)
        cb._vram_used_gb = 8.0
        cb._vram_total_gb = 16.0
        cb._cpu_pct.append(25.0)
        cb._ram_pct.append(30.0)
        cb._cpu_util_val = 25.0
        cb._ram_used_gb = 8.0
        cb._ram_total_gb = 32.0

        panel = cb.get_panel()
        # Render to string to check for N/A
        from rich.console import Console

        console = Console(file=MagicMock(), force_terminal=True, width=120)
        with console.capture() as capture:
            console.print(panel)
        output = capture.get()
        assert "N/A" in output

    def test_gpu_util_fallback_to_torch(self) -> None:
        """_read_gpu_util() should fall back to torch.cuda.utilization."""
        from forgeml.monitoring.hardware import HardwareMonitorCallback

        cb = HardwareMonitorCallback()
        cb._nvml_initialized = False  # pynvml not available

        mock_torch = MagicMock()
        mock_torch.cuda.utilization.return_value = 42.0

        with patch.dict("sys.modules", {"torch": mock_torch}):
            result = cb._read_gpu_util()

        assert result == 42.0
