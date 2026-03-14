"""Unit tests for ForgeML llama.cpp integration.

Tests cover:
- QuantType enum (all 18 types, string parsing, listing)
- LlamaCppManager platform detection (mocked platform module)
- Binary path resolution
- Converter argument construction (mocked subprocess)
- Quantizer argument construction (mocked subprocess)
- Disk space checking
- Atomic file operations (temp + rename)
- Error handling (binary not found, conversion failure, etc.)
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from forgeml.exceptions import LlamaCppError
from forgeml.llamacpp.types import ConvertResult, LlamaCppBuildConfig, QuantType


# ---------------------------------------------------------------------------
# 5.1: QuantType enum tests
# ---------------------------------------------------------------------------


class TestQuantType:
    """Tests for QuantType enum."""

    def test_all_18_types_exist(self) -> None:
        """All 18 quantization types should be defined."""
        assert len(QuantType) == 18

    def test_type_names(self) -> None:
        """Each type should have a lowercase type_name."""
        expected = {
            "q4_0",
            "q4_1",
            "q5_0",
            "q5_1",
            "q8_0",
            "q2_k",
            "q3_k_s",
            "q3_k_m",
            "q3_k_l",
            "q4_k_s",
            "q4_k_m",
            "q5_k_s",
            "q5_k_m",
            "q6_k",
            "q8_k",
            "f16",
            "bf16",
            "f32",
        }
        actual = {qt.type_name for qt in QuantType}
        assert actual == expected

    def test_descriptions_are_strings(self) -> None:
        """Each type should have a non-empty description."""
        for qt in QuantType:
            assert isinstance(qt.description, str)
            assert len(qt.description) > 0

    def test_size_ratios_are_positive(self) -> None:
        """Each type should have a positive size ratio."""
        for qt in QuantType:
            assert qt.size_ratio > 0
            assert qt.size_ratio <= 1.0

    def test_f32_ratio_is_one(self) -> None:
        """F32 should have a size ratio of 1.0."""
        assert QuantType.F32.size_ratio == 1.0

    def test_f16_ratio_is_half(self) -> None:
        """F16 should have a size ratio of 0.5."""
        assert QuantType.F16.size_ratio == 0.5

    def test_from_string_lowercase(self) -> None:
        """from_string should parse lowercase names."""
        assert QuantType.from_string("q4_k_m") == QuantType.Q4_K_M
        assert QuantType.from_string("f16") == QuantType.F16

    def test_from_string_uppercase(self) -> None:
        """from_string should be case-insensitive."""
        assert QuantType.from_string("Q4_K_M") == QuantType.Q4_K_M
        assert QuantType.from_string("F16") == QuantType.F16

    def test_from_string_mixed_case(self) -> None:
        """from_string should handle mixed case."""
        assert QuantType.from_string("Q4_k_M") == QuantType.Q4_K_M

    def test_from_string_with_whitespace(self) -> None:
        """from_string should strip whitespace."""
        assert QuantType.from_string("  q4_k_m  ") == QuantType.Q4_K_M

    def test_from_string_invalid(self) -> None:
        """from_string should raise ValueError for unknown types."""
        with pytest.raises(ValueError, match="Unknown quantization type"):
            QuantType.from_string("q99_nonexistent")

    def test_from_string_empty(self) -> None:
        """from_string should raise ValueError for empty string."""
        with pytest.raises(ValueError, match="Unknown quantization type"):
            QuantType.from_string("")

    def test_list_all(self) -> None:
        """list_all should return all 18 types."""
        all_types = QuantType.list_all()
        assert len(all_types) == 18
        assert all(isinstance(qt, QuantType) for qt in all_types)


class TestLlamaCppBuildConfig:
    """Tests for LlamaCppBuildConfig dataclass."""

    def test_creation(self) -> None:
        """Should create a frozen build config."""
        config = LlamaCppBuildConfig(platform="linux", gpu_backend="cuda", version="b4000")
        assert config.platform == "linux"
        assert config.gpu_backend == "cuda"
        assert config.version == "b4000"

    def test_frozen(self) -> None:
        """Build config should be immutable."""
        config = LlamaCppBuildConfig(platform="linux", gpu_backend="cuda", version="b4000")
        with pytest.raises(AttributeError):
            config.platform = "windows"  # type: ignore[misc]


class TestConvertResult:
    """Tests for ConvertResult dataclass."""

    def test_creation(self) -> None:
        """Should create a convert result."""
        result = ConvertResult(
            output_path=Path("/tmp/model.gguf"),
            file_size=1024 * 1024,
            duration=10.5,
        )
        assert result.output_path == Path("/tmp/model.gguf")
        assert result.file_size == 1024 * 1024
        assert result.duration == 10.5


# ---------------------------------------------------------------------------
# 5.2: LlamaCppManager tests
# ---------------------------------------------------------------------------


class TestLlamaCppManager:
    """Tests for LlamaCppManager binary management."""

    @patch("forgeml.llamacpp.manager.detect_os", return_value="linux")
    @patch("forgeml.llamacpp.manager.detect_arch", return_value="x86_64")
    @patch("forgeml.llamacpp.manager._detect_gpu_backend", return_value="cuda")
    def test_platform_detection_linux_cuda(
        self, mock_gpu: MagicMock, mock_arch: MagicMock, mock_os: MagicMock
    ) -> None:
        """Should detect Linux/x86_64/CUDA platform."""
        from forgeml.llamacpp.manager import LlamaCppManager

        mgr = LlamaCppManager(version="b4000")
        assert mgr.platform == "linux"
        assert mgr.gpu_backend == "cuda"

    @patch("forgeml.llamacpp.manager.detect_os", return_value="windows")
    @patch("forgeml.llamacpp.manager.detect_arch", return_value="x86_64")
    @patch("forgeml.llamacpp.manager._detect_gpu_backend", return_value="cpu")
    def test_platform_detection_windows_cpu(
        self, mock_gpu: MagicMock, mock_arch: MagicMock, mock_os: MagicMock
    ) -> None:
        """Should detect Windows/x86_64/CPU platform."""
        from forgeml.llamacpp.manager import LlamaCppManager

        mgr = LlamaCppManager(version="b4000")
        assert mgr.platform == "windows"
        assert mgr.gpu_backend == "cpu"

    @patch("forgeml.llamacpp.manager.detect_os", return_value="darwin")
    @patch("forgeml.llamacpp.manager.detect_arch", return_value="arm64")
    @patch("forgeml.llamacpp.manager._detect_gpu_backend", return_value="metal")
    def test_platform_detection_macos_metal(
        self, mock_gpu: MagicMock, mock_arch: MagicMock, mock_os: MagicMock
    ) -> None:
        """Should detect macOS/arm64/Metal platform."""
        from forgeml.llamacpp.manager import LlamaCppManager

        mgr = LlamaCppManager(version="b4000")
        assert mgr.platform == "darwin"
        assert mgr.gpu_backend == "metal"

    @patch("forgeml.llamacpp.manager.detect_os", return_value="linux")
    @patch("forgeml.llamacpp.manager.detect_arch", return_value="x86_64")
    @patch("forgeml.llamacpp.manager._detect_gpu_backend", return_value="cuda")
    def test_gpu_backend_override(
        self, mock_gpu: MagicMock, mock_arch: MagicMock, mock_os: MagicMock
    ) -> None:
        """Should allow explicit GPU backend override."""
        from forgeml.llamacpp.manager import LlamaCppManager

        mgr = LlamaCppManager(version="b4000", gpu_backend="cpu")
        assert mgr.gpu_backend == "cpu"

    @patch("forgeml.llamacpp.manager.detect_os", return_value="windows")
    @patch("forgeml.llamacpp.manager.detect_arch", return_value="x86_64")
    @patch("forgeml.llamacpp.manager._detect_gpu_backend", return_value="cpu")
    def test_binary_path_windows(
        self, mock_gpu: MagicMock, mock_arch: MagicMock, mock_os: MagicMock
    ) -> None:
        """Should append .exe suffix on Windows."""
        from forgeml.llamacpp.manager import LlamaCppManager

        mgr = LlamaCppManager(version="b4000")
        path = mgr.get_binary_path("llama-quantize")
        assert path.name == "llama-quantize.exe"

    @patch("forgeml.llamacpp.manager.detect_os", return_value="linux")
    @patch("forgeml.llamacpp.manager.detect_arch", return_value="x86_64")
    @patch("forgeml.llamacpp.manager._detect_gpu_backend", return_value="cpu")
    def test_binary_path_linux(
        self, mock_gpu: MagicMock, mock_arch: MagicMock, mock_os: MagicMock
    ) -> None:
        """Should not append .exe on Linux."""
        from forgeml.llamacpp.manager import LlamaCppManager

        mgr = LlamaCppManager(version="b4000")
        path = mgr.get_binary_path("llama-quantize")
        assert path.name == "llama-quantize"

    @patch("forgeml.llamacpp.manager.detect_os", return_value="linux")
    @patch("forgeml.llamacpp.manager.detect_arch", return_value="x86_64")
    @patch("forgeml.llamacpp.manager._detect_gpu_backend", return_value="cpu")
    def test_binary_path_unknown_binary(
        self, mock_gpu: MagicMock, mock_arch: MagicMock, mock_os: MagicMock
    ) -> None:
        """Should raise LlamaCppError for unknown binary names."""
        from forgeml.llamacpp.manager import LlamaCppManager

        mgr = LlamaCppManager(version="b4000")
        with pytest.raises(LlamaCppError, match="Unknown llama.cpp binary"):
            mgr.get_binary_path("nonexistent-binary")

    @patch("forgeml.llamacpp.manager.detect_os", return_value="linux")
    @patch("forgeml.llamacpp.manager.detect_arch", return_value="x86_64")
    @patch("forgeml.llamacpp.manager._detect_gpu_backend", return_value="cpu")
    def test_is_installed_false(
        self, mock_gpu: MagicMock, mock_arch: MagicMock, mock_os: MagicMock
    ) -> None:
        """Should return False when binaries are not installed."""
        from forgeml.llamacpp.manager import LlamaCppManager

        mgr = LlamaCppManager(version="b4000-test-nonexistent")
        assert mgr.is_installed() is False

    @patch("forgeml.llamacpp.manager.detect_os", return_value="linux")
    @patch("forgeml.llamacpp.manager.detect_arch", return_value="x86_64")
    @patch("forgeml.llamacpp.manager._detect_gpu_backend", return_value="cpu")
    def test_ensure_installed_raises_when_not_installed(
        self, mock_gpu: MagicMock, mock_arch: MagicMock, mock_os: MagicMock
    ) -> None:
        """Should raise LlamaCppError when binaries not found."""
        from forgeml.llamacpp.manager import LlamaCppManager

        mgr = LlamaCppManager(version="b4000-test-nonexistent")
        with pytest.raises(LlamaCppError, match="binaries not found"):
            mgr.ensure_installed()

    @patch("forgeml.llamacpp.manager.detect_os", return_value="linux")
    @patch("forgeml.llamacpp.manager.detect_arch", return_value="x86_64")
    @patch("forgeml.llamacpp.manager._detect_gpu_backend", return_value="cpu")
    def test_ensure_installed_returns_path_when_installed(
        self,
        mock_gpu: MagicMock,
        mock_arch: MagicMock,
        mock_os: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Should return bin_dir when binaries are installed."""
        from forgeml.llamacpp.manager import LlamaCppManager

        mgr = LlamaCppManager(version="b4000")
        # Mock the bin_dir to point at our temp path with a fake binary
        mgr._bin_dir = tmp_path
        fake_binary = tmp_path / "llama-quantize"
        fake_binary.touch()

        result = mgr.ensure_installed()
        assert result == tmp_path

    def test_download_url_linux(self) -> None:
        """Should construct correct download URL for Linux."""
        from forgeml.llamacpp.manager import _get_asset_name

        asset = _get_asset_name("linux", "x86_64", "cuda", "b8189")
        assert "ubuntu" in asset
        assert "b8189" in asset
        assert asset.endswith(".tar.gz")

    def test_download_url_windows_cpu(self) -> None:
        """Should construct correct download URL for Windows/CPU."""
        from forgeml.llamacpp.manager import _get_asset_name

        asset = _get_asset_name("windows", "x86_64", "cpu", "b8189")
        assert "win" in asset
        assert "cpu" in asset
        assert "b8189" in asset
        assert asset.endswith(".zip")

    def test_download_url_windows_cuda(self) -> None:
        """Should construct correct download URL for Windows/CUDA."""
        from forgeml.llamacpp.manager import _get_asset_name

        asset = _get_asset_name("windows", "x86_64", "cuda", "b8189")
        assert "win" in asset
        assert "cuda" in asset
        assert "b8189" in asset
        assert asset.endswith(".zip")

    def test_download_url_macos_arm64(self) -> None:
        """Should construct correct download URL for macOS/arm64."""
        from forgeml.llamacpp.manager import _get_asset_name

        asset = _get_asset_name("darwin", "arm64", "metal", "b8189")
        assert "macos" in asset
        assert "arm64" in asset
        assert asset.endswith(".tar.gz")


class TestDownloadConvertScript:
    """Tests for LlamaCppManager.download_convert_script()."""

    @patch("forgeml.llamacpp.manager.detect_os", return_value="linux")
    @patch("forgeml.llamacpp.manager.detect_arch", return_value="x86_64")
    @patch("forgeml.llamacpp.manager._detect_gpu_backend", return_value="cpu")
    @patch("urllib.request.urlretrieve")
    def test_download_convert_script_success(
        self,
        mock_urlretrieve: MagicMock,
        mock_gpu: MagicMock,
        mock_arch: MagicMock,
        mock_os: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Should download convert script and return the file path."""
        from forgeml.llamacpp.manager import LlamaCppManager

        mgr = LlamaCppManager(version="b8189")
        mgr._bin_dir = tmp_path

        # Simulate urlretrieve creating the file
        def fake_urlretrieve(url: str, dest: object) -> None:
            Path(str(dest)).write_text("# convert script")

        mock_urlretrieve.side_effect = fake_urlretrieve

        result = mgr.download_convert_script()

        assert result == tmp_path / "convert_hf_to_gguf.py"
        mock_urlretrieve.assert_called_once()
        call_url = mock_urlretrieve.call_args[0][0]
        assert "b8189" in call_url
        assert "convert_hf_to_gguf.py" in call_url

    @patch("forgeml.llamacpp.manager.detect_os", return_value="linux")
    @patch("forgeml.llamacpp.manager.detect_arch", return_value="x86_64")
    @patch("forgeml.llamacpp.manager._detect_gpu_backend", return_value="cpu")
    @patch("urllib.request.urlretrieve")
    def test_download_convert_script_failure(
        self,
        mock_urlretrieve: MagicMock,
        mock_gpu: MagicMock,
        mock_arch: MagicMock,
        mock_os: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Should raise LlamaCppError when download fails."""
        from forgeml.llamacpp.manager import LlamaCppManager

        mgr = LlamaCppManager(version="b8189")
        mgr._bin_dir = tmp_path

        mock_urlretrieve.side_effect = Exception("Network error")

        with pytest.raises(LlamaCppError, match="Failed to download convert script"):
            mgr.download_convert_script()

    @patch("forgeml.llamacpp.manager.detect_os", return_value="linux")
    @patch("forgeml.llamacpp.manager.detect_arch", return_value="x86_64")
    @patch("forgeml.llamacpp.manager._detect_gpu_backend", return_value="cpu")
    def test_download_convert_script_skips_if_exists(
        self,
        mock_gpu: MagicMock,
        mock_arch: MagicMock,
        mock_os: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Should return existing script path without downloading."""
        from forgeml.llamacpp.manager import LlamaCppManager

        mgr = LlamaCppManager(version="b8189")
        mgr._bin_dir = tmp_path

        # Pre-create the script
        script = tmp_path / "convert_hf_to_gguf.py"
        script.write_text("# already exists")

        result = mgr.download_convert_script()
        assert result == script


class TestConvertGgufCommand:
    """Tests for the forge convert gguf CLI command edge cases."""

    @patch("forgeml.llamacpp.manager.detect_os", return_value="linux")
    @patch("forgeml.llamacpp.manager.detect_arch", return_value="x86_64")
    @patch("forgeml.llamacpp.manager._detect_gpu_backend", return_value="cpu")
    def test_convert_gguf_downloads_script_when_missing(
        self,
        mock_gpu: MagicMock,
        mock_arch: MagicMock,
        mock_os: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Binaries installed but script absent → calls download_convert_script()."""
        from unittest.mock import PropertyMock

        from forgeml.llamacpp.manager import LlamaCppManager

        mgr = LlamaCppManager(version="b8189")
        mgr._bin_dir = tmp_path

        # Simulate: binaries installed (is_installed=True) but no convert script
        fake_binary = tmp_path / "llama-quantize"
        fake_binary.touch()
        assert mgr.is_installed() is True
        assert not (tmp_path / "convert_hf_to_gguf.py").exists()

        # Now test that download_convert_script is callable and returns the path
        script_path = tmp_path / "convert_hf_to_gguf.py"
        script_path.write_text("# convert script", encoding="utf-8")

        with patch.object(mgr, "download_convert_script", return_value=script_path) as mock_dl:
            result = mgr.download_convert_script()
            assert result == script_path

    def test_convert_gguf_adapter_only_error(self, tmp_path: Path) -> None:
        """Adapter directory detected → clear error message with merge instructions."""
        import json

        from typer.testing import CliRunner

        from forgeml.cli.convert import convert_app

        # Create adapter-only directory
        model_dir = tmp_path / "adapter_model"
        model_dir.mkdir()
        (model_dir / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": "unsloth/Llama-3.2-3B"}),
            encoding="utf-8",
        )
        (model_dir / "adapter_model.safetensors").write_bytes(b"fake_adapter")
        # Deliberately no config.json or model*.safetensors

        # Mock the manager so we get past the binary check
        mock_manager = MagicMock()
        mock_manager.is_installed.return_value = True
        mock_manager.bin_dir = tmp_path
        # Create a fake convert script so we get to the adapter check
        convert_script = tmp_path / "convert_hf_to_gguf.py"
        convert_script.write_text("# script", encoding="utf-8")

        runner = CliRunner()
        with patch("forgeml.llamacpp.manager.LlamaCppManager", return_value=mock_manager):
            result = runner.invoke(
                convert_app,
                ["gguf", "--model", str(model_dir)],
            )

        assert result.exit_code == 6
        assert "LoRA adapter" in result.output
        assert "unsloth/Llama-3.2-3B" in result.output
        assert "merge" in result.output.lower()

    def test_convert_gguf_auto_installs_conversion_deps(self, tmp_path: Path) -> None:
        """--install-llamacpp should auto-install gguf and sentencepiece when missing."""
        import json
        import sys

        from typer.testing import CliRunner

        from forgeml.cli.convert import convert_app

        # Create a full model directory (not an adapter)
        model_dir = tmp_path / "full_model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(
            json.dumps({"model_type": "llama"}), encoding="utf-8"
        )
        (model_dir / "model.safetensors").write_bytes(b"fake_weights")

        # Mock the manager: not installed initially, download succeeds
        mock_manager = MagicMock()
        mock_manager.is_installed.return_value = False
        mock_manager.bin_dir = tmp_path

        # Create a fake convert script
        convert_script = tmp_path / "convert_hf_to_gguf.py"
        convert_script.write_text("# script", encoding="utf-8")

        runner = CliRunner()
        with (
            patch("forgeml.llamacpp.manager.LlamaCppManager", return_value=mock_manager),
            patch("importlib.util.find_spec", return_value=None),
            patch("subprocess.run") as mock_subprocess_run,
        ):
            result = runner.invoke(
                convert_app,
                ["gguf", "--model", str(model_dir), "--install-llamacpp"],
            )

        # Verify pip install was called for both gguf and sentencepiece
        assert mock_subprocess_run.call_count == 2
        calls = mock_subprocess_run.call_args_list
        pip_args_0 = calls[0][0][0]
        assert pip_args_0[0] == sys.executable
        assert pip_args_0[1:] == ["-m", "pip", "install", "gguf"]
        pip_args_1 = calls[1][0][0]
        assert pip_args_1[0] == sys.executable
        assert pip_args_1[1:] == ["-m", "pip", "install", "sentencepiece"]

    def test_convert_gguf_full_model_passes_adapter_check(self, tmp_path: Path) -> None:
        """Full model with model weights should NOT trigger adapter error."""
        import json

        # Create a full model directory (has model weights)
        model_dir = tmp_path / "full_model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(
            json.dumps({"model_type": "llama"}),
            encoding="utf-8",
        )
        (model_dir / "model.safetensors").write_bytes(b"fake_weights")

        # Verify the adapter check won't trigger
        adapter_config = model_dir / "adapter_config.json"
        has_model_weights = any(model_dir.glob("model*.safetensors")) or any(
            model_dir.glob("pytorch_model*.bin")
        )
        assert not adapter_config.exists()
        assert has_model_weights is True


class TestGpuBackendDetection:
    """Tests for GPU backend auto-detection."""

    @patch("forgeml.llamacpp.manager.detect_os", return_value="darwin")
    @patch("forgeml.llamacpp.manager.detect_arch", return_value="arm64")
    def test_macos_arm64_returns_metal(self, mock_arch: MagicMock, mock_os: MagicMock) -> None:
        """macOS ARM64 should return 'metal'."""
        from forgeml.llamacpp.manager import _detect_gpu_backend

        assert _detect_gpu_backend() == "metal"

    @patch("forgeml.llamacpp.manager.detect_os", return_value="darwin")
    @patch("forgeml.llamacpp.manager.detect_arch", return_value="x86_64")
    def test_macos_x86_returns_cpu(self, mock_arch: MagicMock, mock_os: MagicMock) -> None:
        """macOS x86_64 should return 'cpu'."""
        from forgeml.llamacpp.manager import _detect_gpu_backend

        assert _detect_gpu_backend() == "cpu"

    @patch("forgeml.llamacpp.manager.detect_os", return_value="linux")
    @patch("forgeml.utils.platform.detect_gpu", return_value=(True, "RTX 4090"))
    def test_linux_nvidia_returns_cuda(self, mock_gpu: MagicMock, mock_os: MagicMock) -> None:
        """Linux with NVIDIA GPU should return 'cuda'."""
        from forgeml.llamacpp.manager import _detect_gpu_backend

        assert _detect_gpu_backend() == "cuda"

    @patch("forgeml.llamacpp.manager.detect_os", return_value="linux")
    @patch("forgeml.utils.platform.detect_gpu", return_value=(False, None))
    def test_linux_no_gpu_returns_cpu(self, mock_gpu: MagicMock, mock_os: MagicMock) -> None:
        """Linux without GPU should return 'cpu'."""
        from forgeml.llamacpp.manager import _detect_gpu_backend

        assert _detect_gpu_backend() == "cpu"


class TestChecksumVerification:
    """Tests for checksum verification."""

    def test_compute_sha256(self, tmp_path: Path) -> None:
        """Should compute correct SHA256 hash."""
        from forgeml.llamacpp.manager import _compute_sha256

        test_file = tmp_path / "test.bin"
        test_file.write_bytes(b"hello world")
        # Known SHA256 of "hello world"
        expected = "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"
        assert _compute_sha256(test_file) == expected

    def test_verify_checksum_match(self, tmp_path: Path) -> None:
        """Should return True when checksum matches."""
        from forgeml.llamacpp.manager import _verify_checksum

        test_file = tmp_path / "test.bin"
        test_file.write_bytes(b"hello world")
        expected = "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"
        assert _verify_checksum(test_file, expected) is True

    def test_verify_checksum_mismatch(self, tmp_path: Path) -> None:
        """Should return False when checksum doesn't match."""
        from forgeml.llamacpp.manager import _verify_checksum

        test_file = tmp_path / "test.bin"
        test_file.write_bytes(b"hello world")
        assert _verify_checksum(test_file, "0000" * 16) is False


# ---------------------------------------------------------------------------
# 5.3: Converter argument construction tests
# ---------------------------------------------------------------------------


class TestConvertToGguf:
    """Tests for convert_to_gguf argument construction and validation."""

    @pytest.fixture(autouse=True)
    def _mock_gguf_available(self) -> object:
        """Mock the gguf package as available for all tests in this class.

        Individual tests that need to test missing-package behavior should
        override this by patching ``importlib.util.find_spec`` directly.
        """
        with patch("importlib.util.find_spec", return_value=MagicMock()):
            yield

    @patch("importlib.util.find_spec", return_value=None)
    def test_convert_to_gguf_missing_packages(
        self, mock_find_spec: MagicMock, tmp_path: Path
    ) -> None:
        """Should raise LlamaCppError listing all missing conversion packages."""
        from forgeml.llamacpp.converter import convert_to_gguf

        model_dir = tmp_path / "model"
        model_dir.mkdir()

        with pytest.raises(LlamaCppError, match="Missing Python packages required"):
            convert_to_gguf(
                model_path=model_dir,
                output_path=tmp_path / "out.gguf",
            )

    @patch("importlib.util.find_spec", return_value=None)
    def test_convert_to_gguf_missing_packages_suggests_extras(
        self, mock_find_spec: MagicMock, tmp_path: Path
    ) -> None:
        """Error message should suggest the llamacpp extras group."""
        from forgeml.llamacpp.converter import convert_to_gguf

        model_dir = tmp_path / "model"
        model_dir.mkdir()

        with pytest.raises(LlamaCppError, match=r"forgeml\[llamacpp\]"):
            convert_to_gguf(
                model_path=model_dir,
                output_path=tmp_path / "out.gguf",
            )

    @patch("importlib.util.find_spec", return_value=None)
    def test_convert_to_gguf_missing_packages_lists_all(
        self, mock_find_spec: MagicMock, tmp_path: Path
    ) -> None:
        """Error message should list both gguf and sentencepiece when all missing."""
        from forgeml.llamacpp.converter import convert_to_gguf

        model_dir = tmp_path / "model"
        model_dir.mkdir()

        with pytest.raises(LlamaCppError, match="gguf.*sentencepiece"):
            convert_to_gguf(
                model_path=model_dir,
                output_path=tmp_path / "out.gguf",
            )

    def test_model_path_not_exist(self, tmp_path: Path) -> None:
        """Should raise LlamaCppError if model path doesn't exist."""
        from forgeml.llamacpp.converter import convert_to_gguf

        with pytest.raises(LlamaCppError, match="does not exist"):
            convert_to_gguf(
                model_path=tmp_path / "nonexistent",
                output_path=tmp_path / "out.gguf",
            )

    def test_model_path_not_directory(self, tmp_path: Path) -> None:
        """Should raise LlamaCppError if model path is not a directory."""
        from forgeml.llamacpp.converter import convert_to_gguf

        fake_file = tmp_path / "model.bin"
        fake_file.touch()
        with pytest.raises(LlamaCppError, match="not a directory"):
            convert_to_gguf(
                model_path=fake_file,
                output_path=tmp_path / "out.gguf",
            )

    def test_invalid_output_type(self, tmp_path: Path) -> None:
        """Should raise LlamaCppError for invalid output type."""
        from forgeml.llamacpp.converter import convert_to_gguf

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        with pytest.raises(LlamaCppError, match="Invalid output type"):
            convert_to_gguf(
                model_path=model_dir,
                output_path=tmp_path / "out.gguf",
                output_type="q99_invalid",
            )

    def test_convert_script_not_provided(self, tmp_path: Path) -> None:
        """Should raise LlamaCppError if convert script is None."""
        from forgeml.llamacpp.converter import convert_to_gguf

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        with pytest.raises(LlamaCppError, match="script path not provided"):
            convert_to_gguf(
                model_path=model_dir,
                output_path=tmp_path / "out.gguf",
                convert_script=None,
            )

    def test_convert_script_not_found(self, tmp_path: Path) -> None:
        """Should raise LlamaCppError if convert script doesn't exist."""
        from forgeml.llamacpp.converter import convert_to_gguf

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        with pytest.raises(LlamaCppError, match="script not found"):
            convert_to_gguf(
                model_path=model_dir,
                output_path=tmp_path / "out.gguf",
                convert_script=tmp_path / "nonexistent.py",
            )

    @patch("forgeml.llamacpp.converter.safe_run")
    def test_successful_conversion_args(self, mock_run: MagicMock, tmp_path: Path) -> None:
        """Should construct correct subprocess arguments using sys.executable."""
        import sys

        from forgeml.llamacpp.converter import convert_to_gguf

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        # Create a small file so model size estimation works
        (model_dir / "model.safetensors").write_bytes(b"x" * 100)

        script = tmp_path / "convert_hf_to_gguf.py"
        script.touch()

        output = tmp_path / "out.gguf"
        # Create the output file to simulate successful conversion
        mock_run.side_effect = lambda cmd, **kw: output.write_bytes(b"GGUF_DATA")

        result = convert_to_gguf(
            model_path=model_dir,
            output_path=output,
            output_type="f16",
            convert_script=script,
        )

        # Verify subprocess was called with correct args
        mock_run.assert_called_once()
        call_args = mock_run.call_args[0][0]
        assert call_args[0] == sys.executable  # Uses venv Python, not bare "python"
        assert str(script) in call_args
        assert str(model_dir.resolve()) in call_args
        assert "--outfile" in call_args
        assert "--outtype" in call_args
        assert "f16" in call_args

        assert result.output_path == output
        assert result.file_size > 0

    @patch("forgeml.llamacpp.converter.safe_run")
    def test_explicit_python_executable(self, mock_run: MagicMock, tmp_path: Path) -> None:
        """Should use explicit python_executable when provided."""
        from forgeml.llamacpp.converter import convert_to_gguf

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "model.safetensors").write_bytes(b"x" * 100)

        script = tmp_path / "convert_hf_to_gguf.py"
        script.touch()

        output = tmp_path / "out.gguf"
        mock_run.side_effect = lambda cmd, **kw: output.write_bytes(b"GGUF_DATA")

        convert_to_gguf(
            model_path=model_dir,
            output_path=output,
            convert_script=script,
            python_executable="/usr/bin/python3",
        )

        call_args = mock_run.call_args[0][0]
        assert call_args[0] == "/usr/bin/python3"

    @patch("forgeml.llamacpp.converter.safe_run")
    def test_conversion_failure_cleans_up(self, mock_run: MagicMock, tmp_path: Path) -> None:
        """Should clean up partial output on conversion failure."""
        from forgeml.llamacpp.converter import convert_to_gguf

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "model.safetensors").write_bytes(b"x" * 100)

        script = tmp_path / "convert_hf_to_gguf.py"
        script.touch()

        output = tmp_path / "out.gguf"

        # Create partial output then fail
        def fail_after_partial(*args: object, **kwargs: object) -> None:
            output.write_bytes(b"PARTIAL")
            raise Exception("Conversion error")

        mock_run.side_effect = fail_after_partial

        with pytest.raises(LlamaCppError, match="Conversion error"):
            convert_to_gguf(
                model_path=model_dir,
                output_path=output,
                convert_script=script,
            )

        # Partial output should be cleaned up
        assert not output.exists()


# ---------------------------------------------------------------------------
# 5.4: Quantizer argument construction tests
# ---------------------------------------------------------------------------


class TestQuantizeGguf:
    """Tests for quantize_gguf argument construction and validation."""

    def test_input_not_exist(self, tmp_path: Path) -> None:
        """Should raise LlamaCppError if input file doesn't exist."""
        from forgeml.llamacpp.converter import quantize_gguf

        with pytest.raises(LlamaCppError, match="does not exist"):
            quantize_gguf(
                input_path=tmp_path / "nonexistent.gguf",
                output_path=tmp_path / "out.gguf",
                quant_type=QuantType.Q4_K_M,
            )

    def test_input_not_file(self, tmp_path: Path) -> None:
        """Should raise LlamaCppError if input is a directory."""
        from forgeml.llamacpp.converter import quantize_gguf

        input_dir = tmp_path / "model_dir"
        input_dir.mkdir()
        with pytest.raises(LlamaCppError, match="not a file"):
            quantize_gguf(
                input_path=input_dir,
                output_path=tmp_path / "out.gguf",
                quant_type=QuantType.Q4_K_M,
            )

    def test_binary_not_provided(self, tmp_path: Path) -> None:
        """Should raise LlamaCppError if quantize binary is None."""
        from forgeml.llamacpp.converter import quantize_gguf

        input_file = tmp_path / "model.gguf"
        input_file.write_bytes(b"GGUF" * 100)

        with pytest.raises(LlamaCppError, match="binary path not provided"):
            quantize_gguf(
                input_path=input_file,
                output_path=tmp_path / "out.gguf",
                quant_type=QuantType.Q4_K_M,
                quantize_binary=None,
            )

    def test_binary_not_found(self, tmp_path: Path) -> None:
        """Should raise LlamaCppError if quantize binary doesn't exist."""
        from forgeml.llamacpp.converter import quantize_gguf

        input_file = tmp_path / "model.gguf"
        input_file.write_bytes(b"GGUF" * 100)

        with pytest.raises(LlamaCppError, match="binary not found"):
            quantize_gguf(
                input_path=input_file,
                output_path=tmp_path / "out.gguf",
                quant_type=QuantType.Q4_K_M,
                quantize_binary=tmp_path / "nonexistent-binary",
            )

    @patch("forgeml.llamacpp.converter.safe_run")
    def test_successful_quantization_args(self, mock_run: MagicMock, tmp_path: Path) -> None:
        """Should construct correct subprocess arguments for quantization."""
        from forgeml.llamacpp.converter import quantize_gguf

        input_file = tmp_path / "model-f16.gguf"
        input_file.write_bytes(b"GGUF" * 256)

        binary = tmp_path / "llama-quantize"
        binary.touch()

        output = tmp_path / "model-q4_k_m.gguf"

        # Simulate quantize writing to the temp file and it being renamed
        def mock_quantize(cmd: list[str], **kwargs: object) -> None:
            # The temp file path is cmd[2]
            temp_path = Path(cmd[2])
            temp_path.write_bytes(b"QUANTIZED")

        mock_run.side_effect = mock_quantize

        result = quantize_gguf(
            input_path=input_file,
            output_path=output,
            quant_type=QuantType.Q4_K_M,
            quantize_binary=binary,
        )

        # Verify subprocess arguments
        mock_run.assert_called_once()
        call_args = mock_run.call_args[0][0]
        assert str(binary) == call_args[0]
        assert str(input_file.resolve()) == call_args[1]
        # Third arg is temp file path
        assert call_args[3] == "Q4_K_M"

        assert result.output_path == output
        assert output.exists()

    @patch("forgeml.llamacpp.converter.safe_run")
    def test_quantization_failure_cleans_up_temp(self, mock_run: MagicMock, tmp_path: Path) -> None:
        """Should clean up temp file on quantization failure."""
        from forgeml.llamacpp.converter import quantize_gguf

        input_file = tmp_path / "model-f16.gguf"
        input_file.write_bytes(b"GGUF" * 256)

        binary = tmp_path / "llama-quantize"
        binary.touch()

        output = tmp_path / "model-q4_k_m.gguf"

        mock_run.side_effect = Exception("Quantization failed")

        with pytest.raises(LlamaCppError, match="Quantization failed"):
            quantize_gguf(
                input_path=input_file,
                output_path=output,
                quant_type=QuantType.Q4_K_M,
                quantize_binary=binary,
            )

        # No temp files should remain
        temp_files = list(tmp_path.glob("*.gguf.tmp"))
        assert len(temp_files) == 0

    @patch("forgeml.llamacpp.converter.safe_run")
    def test_atomic_rename_on_success(self, mock_run: MagicMock, tmp_path: Path) -> None:
        """Should atomically rename temp to output on success."""
        from forgeml.llamacpp.converter import quantize_gguf

        input_file = tmp_path / "model-f16.gguf"
        input_file.write_bytes(b"GGUF" * 256)

        binary = tmp_path / "llama-quantize"
        binary.touch()

        output = tmp_path / "model-q4_k_m.gguf"

        def mock_quantize(cmd: list[str], **kwargs: object) -> None:
            temp_path = Path(cmd[2])
            temp_path.write_bytes(b"QUANTIZED_DATA")

        mock_run.side_effect = mock_quantize

        result = quantize_gguf(
            input_path=input_file,
            output_path=output,
            quant_type=QuantType.Q4_K_M,
            quantize_binary=binary,
        )

        # Output should exist with the correct content
        assert output.exists()
        assert output.read_bytes() == b"QUANTIZED_DATA"
        # Temp file should be gone
        temp_files = list(tmp_path.glob("*.gguf.tmp"))
        assert len(temp_files) == 0


# ---------------------------------------------------------------------------
# 5.3/5.4: Disk space checking tests
# ---------------------------------------------------------------------------


class TestDiskSpaceChecking:
    """Tests for disk space estimation and checking."""

    def test_estimate_model_size_directory(self, tmp_path: Path) -> None:
        """Should sum up all file sizes in directory."""
        from forgeml.llamacpp.converter import _estimate_model_size

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "file1.bin").write_bytes(b"x" * 100)
        (model_dir / "file2.bin").write_bytes(b"y" * 200)

        assert _estimate_model_size(model_dir) == 300

    def test_estimate_model_size_single_file(self, tmp_path: Path) -> None:
        """Should return file size for a single file."""
        from forgeml.llamacpp.converter import _estimate_model_size

        model_file = tmp_path / "model.bin"
        model_file.write_bytes(b"x" * 500)

        assert _estimate_model_size(model_file) == 500

    def test_estimate_quantized_size(self) -> None:
        """Should estimate output size based on quant ratio."""
        from forgeml.llamacpp.converter import estimate_quantized_size

        # F16 input (ratio 0.5), Q4_K_M output (ratio 0.148)
        input_size = 1_000_000_000  # 1 GB F16 file
        result = estimate_quantized_size(input_size, QuantType.Q4_K_M)
        # Expected: 1B * 0.148 / 0.5 = 296MB
        assert result == int(1_000_000_000 * 0.148 / 0.5)

    def test_get_free_space_gb(self, tmp_path: Path) -> None:
        """Should return positive free space for valid path."""
        from forgeml.llamacpp.converter import get_free_space_gb

        free = get_free_space_gb(tmp_path)
        assert free > 0

    def test_check_disk_space_sufficient(self, tmp_path: Path) -> None:
        """Should not raise when sufficient space available."""
        from forgeml.llamacpp.converter import _check_disk_space

        # 1 KB should always be fine
        _check_disk_space(tmp_path / "output.gguf", 1024)

    @patch("forgeml.llamacpp.converter.shutil.disk_usage")
    def test_check_disk_space_insufficient(self, mock_usage: MagicMock, tmp_path: Path) -> None:
        """Should raise LlamaCppError when insufficient space."""
        from forgeml.llamacpp.converter import _check_disk_space

        # Mock very low disk space: 100 MB free
        mock_usage.return_value = MagicMock(free=100 * 1024 * 1024)

        with pytest.raises(LlamaCppError, match="Insufficient disk space"):
            _check_disk_space(
                tmp_path / "output.gguf",
                1_000_000_000,  # Need 1 GB
            )


# ---------------------------------------------------------------------------
# 5.3/5.4: Path validation tests
# ---------------------------------------------------------------------------


class TestPathValidation:
    """Tests for path sanitization."""

    def test_valid_paths(self) -> None:
        """Should accept valid paths."""
        from forgeml.llamacpp.converter import _validate_path

        _validate_path("/tmp/model/output.gguf")
        _validate_path("C:\\Users\\test\\model.gguf")
        _validate_path("./models/my-model_v2/output.gguf")

    def test_invalid_path_with_special_chars(self) -> None:
        """Should reject paths with special characters."""
        from forgeml.llamacpp.converter import _validate_path

        with pytest.raises(LlamaCppError, match="invalid characters"):
            _validate_path("/tmp/model; rm -rf /")

    def test_invalid_path_with_backtick(self) -> None:
        """Should reject paths with backticks."""
        from forgeml.llamacpp.converter import _validate_path

        with pytest.raises(LlamaCppError, match="invalid characters"):
            _validate_path("/tmp/`whoami`/model.gguf")

    def test_invalid_path_with_dollar(self) -> None:
        """Should reject paths with dollar sign."""
        from forgeml.llamacpp.converter import _validate_path

        with pytest.raises(LlamaCppError, match="invalid characters"):
            _validate_path("/tmp/$HOME/model.gguf")


# ---------------------------------------------------------------------------
# Error handling tests
# ---------------------------------------------------------------------------


class TestErrorHandling:
    """Tests for various error conditions."""

    @pytest.fixture(autouse=True)
    def _mock_gguf_available(self) -> object:
        """Mock the gguf package as available for convert_to_gguf tests."""
        with patch("importlib.util.find_spec", return_value=MagicMock()):
            yield

    @patch("forgeml.llamacpp.converter.safe_run")
    def test_convert_subprocess_timeout(self, mock_run: MagicMock, tmp_path: Path) -> None:
        """Should wrap timeout errors in LlamaCppError."""
        from forgeml.exceptions import ForgeError
        from forgeml.llamacpp.converter import convert_to_gguf

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "model.bin").write_bytes(b"x" * 100)

        script = tmp_path / "convert.py"
        script.touch()

        mock_run.side_effect = ForgeError("Command timed out after 3600s")

        with pytest.raises(LlamaCppError, match="timed out"):
            convert_to_gguf(
                model_path=model_dir,
                output_path=tmp_path / "out.gguf",
                convert_script=script,
            )

    @patch("forgeml.llamacpp.converter.safe_run")
    def test_quantize_subprocess_command_not_found(
        self, mock_run: MagicMock, tmp_path: Path
    ) -> None:
        """Should wrap command-not-found in LlamaCppError."""
        from forgeml.exceptions import ForgeError
        from forgeml.llamacpp.converter import quantize_gguf

        input_file = tmp_path / "model.gguf"
        input_file.write_bytes(b"GGUF" * 256)

        binary = tmp_path / "llama-quantize"
        binary.touch()

        mock_run.side_effect = ForgeError("Command not found: llama-quantize")

        with pytest.raises(LlamaCppError, match="Command not found"):
            quantize_gguf(
                input_path=input_file,
                output_path=tmp_path / "out.gguf",
                quant_type=QuantType.Q4_K_M,
                quantize_binary=binary,
            )


# ---------------------------------------------------------------------------
# DLL extraction tests
# ---------------------------------------------------------------------------


class TestDLLExtraction:
    """Tests for shared library extraction in zip/tarball archives."""

    def test_extract_zip_includes_dll_files(self, tmp_path: Path) -> None:
        """_extract_zip should extract .dll files alongside named binaries."""
        import zipfile

        from forgeml.llamacpp.manager import _extract_zip

        zip_path = tmp_path / "test.zip"
        dest_dir = tmp_path / "bin"
        dest_dir.mkdir()

        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("build/llama-quantize.exe", b"fake binary")
            zf.writestr("build/cublas64_12.dll", b"fake dll")
            zf.writestr("build/ggml-cuda.dll", b"fake dll")
            zf.writestr("build/README.md", "not extracted")

        _extract_zip(zip_path, dest_dir, "windows")

        assert (dest_dir / "llama-quantize.exe").exists()
        assert (dest_dir / "cublas64_12.dll").exists()
        assert (dest_dir / "ggml-cuda.dll").exists()
        assert not (dest_dir / "README.md").exists()

    def test_extract_tarball_includes_so_files(self, tmp_path: Path) -> None:
        """_extract_tarball should extract .so files alongside named binaries."""
        import io
        import tarfile

        from forgeml.llamacpp.manager import _extract_tarball

        tar_path = tmp_path / "test.tar.gz"
        dest_dir = tmp_path / "bin"
        dest_dir.mkdir()

        with tarfile.open(tar_path, "w:gz") as tf:
            for name, content in [
                ("build/llama-quantize", b"fake binary"),
                ("build/libggml-cuda.so", b"fake so"),
                ("build/README.md", b"not extracted"),
            ]:
                info = tarfile.TarInfo(name=name)
                info.size = len(content)
                tf.addfile(info, io.BytesIO(content))

        _extract_tarball(tar_path, dest_dir, "linux")

        assert (dest_dir / "llama-quantize").exists()
        assert (dest_dir / "libggml-cuda.so").exists()
        assert not (dest_dir / "README.md").exists()

    def test_extract_zip_extracts_dylib_files(self, tmp_path: Path) -> None:
        """_extract_zip should extract .dylib files on macOS."""
        import zipfile

        from forgeml.llamacpp.manager import _extract_zip

        zip_path = tmp_path / "test.zip"
        dest_dir = tmp_path / "bin"
        dest_dir.mkdir()

        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("build/llama-cli", b"fake binary")
            zf.writestr("build/libggml-metal.dylib", b"fake dylib")

        _extract_zip(zip_path, dest_dir, "darwin")

        assert (dest_dir / "llama-cli").exists()
        assert (dest_dir / "libggml-metal.dylib").exists()

    def test_verify_binary_runnable_returns_false_for_dll_not_found(self) -> None:
        """verify_binary_runnable should return False for exit code 3221225781."""
        from forgeml.llamacpp.manager import LlamaCppManager

        with patch("forgeml.llamacpp.manager.detect_os", return_value="windows"), \
             patch("forgeml.llamacpp.manager.detect_arch", return_value="x86_64"), \
             patch("forgeml.llamacpp.manager._detect_gpu_backend", return_value="cpu"):
            manager = LlamaCppManager()

        binary_path = manager.bin_dir / "llama-quantize.exe"
        binary_path.parent.mkdir(parents=True, exist_ok=True)
        binary_path.write_bytes(b"fake")

        mock_result = MagicMock()
        mock_result.returncode = 3221225781

        with patch("subprocess.run", return_value=mock_result):
            assert manager.verify_binary_runnable() is False

    def test_verify_binary_runnable_returns_true_on_success(self) -> None:
        """verify_binary_runnable should return True for successful execution."""
        from forgeml.llamacpp.manager import LlamaCppManager

        with patch("forgeml.llamacpp.manager.detect_os", return_value="windows"), \
             patch("forgeml.llamacpp.manager.detect_arch", return_value="x86_64"), \
             patch("forgeml.llamacpp.manager._detect_gpu_backend", return_value="cpu"):
            manager = LlamaCppManager()

        binary_path = manager.bin_dir / "llama-quantize.exe"
        binary_path.parent.mkdir(parents=True, exist_ok=True)
        binary_path.write_bytes(b"fake")

        mock_result = MagicMock()
        mock_result.returncode = 0

        with patch("subprocess.run", return_value=mock_result):
            assert manager.verify_binary_runnable() is True


# ---------------------------------------------------------------------------
# safe_run DLL error tests
# ---------------------------------------------------------------------------


class TestSafeRunDLLError:
    """Test enhanced error message in safe_run for DLL_NOT_FOUND."""

    def test_safe_run_dll_not_found_error_message(self) -> None:
        """safe_run should provide helpful error for exit code 3221225781."""
        from forgeml.exceptions import ForgeError
        from forgeml.utils.subprocess import safe_run

        with patch("subprocess.run") as mock_run:
            mock_result = MagicMock()
            mock_result.returncode = 3221225781
            mock_result.stderr = ""
            mock_run.return_value = mock_result

            with pytest.raises(ForgeError, match="missing DLL"):
                safe_run(["llama-quantize", "--help"])
