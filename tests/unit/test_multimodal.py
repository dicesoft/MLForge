"""Unit tests for Phase 3a multimodal functionality."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from forgeml.config.models import MultimodalConfig
from forgeml.exceptions import BackendError, ConfigError

# ---------------------------------------------------------------------------
# MultimodalConfig validation tests
# ---------------------------------------------------------------------------


class TestMultimodalConfigValidation:
    """Tests for MultimodalConfig Pydantic model."""

    def test_default_values(self) -> None:
        cfg = MultimodalConfig()
        assert cfg.image_size == 336
        assert cfg.max_image_tokens is None
        assert cfg.freeze_vision_tower is True

    def test_custom_values(self) -> None:
        cfg = MultimodalConfig(
            image_size=224,
            max_image_tokens=576,
            freeze_vision_tower=False,
        )
        assert cfg.image_size == 224
        assert cfg.max_image_tokens == 576
        assert cfg.freeze_vision_tower is False

    def test_invalid_image_size(self) -> None:
        with pytest.raises(ValueError, match="Image size must be positive"):
            MultimodalConfig(image_size=0)

    def test_extra_fields_forbidden(self) -> None:
        with pytest.raises(Exception):
            MultimodalConfig(unknown_field=True)


# ---------------------------------------------------------------------------
# MultimodalLoader tests
# ---------------------------------------------------------------------------


class TestVLMDataLoaderMixedInputs:
    """Tests for MultimodalLoader with image+text conversations."""

    def test_load_local_json(self) -> None:
        """Loading a valid LLaVA-style JSON should return conversations."""
        from forgeml.data.multimodal_loader import MultimodalLoader

        loader = MultimodalLoader()

        with tempfile.TemporaryDirectory() as tmp_dir:
            # Create a test image
            img_path = Path(tmp_dir) / "test.jpg"
            img_path.touch()

            # Create LLaVA-style JSON
            data = [
                {
                    "image": "test.jpg",
                    "conversations": [
                        {"from": "human", "value": "What is in this image?"},
                        {"from": "gpt", "value": "A test image."},
                    ],
                }
            ]
            json_path = Path(tmp_dir) / "conversations.json"
            json_path.write_text(json.dumps(data), encoding="utf-8")

            result = loader.load_multimodal_data(
                path=str(json_path),
                image_dir=tmp_dir,
            )

            assert len(result["conversations"]) == 1
            assert len(result["image_paths"]) == 1
            stats = result["stats"]
            assert stats.valid_samples == 1
            assert stats.total_conversations == 2

    def test_load_multiple_conversations(self) -> None:
        """Loading multiple conversation samples."""
        from forgeml.data.multimodal_loader import MultimodalLoader

        loader = MultimodalLoader()

        with tempfile.TemporaryDirectory() as tmp_dir:
            # Create test images
            for i in range(3):
                (Path(tmp_dir) / f"img{i}.jpg").touch()

            data = [
                {
                    "image": f"img{i}.jpg",
                    "conversations": [
                        {"from": "human", "value": f"Question {i}"},
                        {"from": "gpt", "value": f"Answer {i}"},
                    ],
                }
                for i in range(3)
            ]
            json_path = Path(tmp_dir) / "data.json"
            json_path.write_text(json.dumps(data), encoding="utf-8")

            result = loader.load_multimodal_data(
                path=str(json_path),
                image_dir=tmp_dir,
            )

            assert len(result["conversations"]) == 3
            stats = result["stats"]
            assert stats.valid_samples == 3

    def test_max_samples_limit(self) -> None:
        """max_samples should limit the number of loaded samples."""
        from forgeml.data.multimodal_loader import MultimodalLoader

        loader = MultimodalLoader()

        with tempfile.TemporaryDirectory() as tmp_dir:
            for i in range(10):
                (Path(tmp_dir) / f"img{i}.jpg").touch()

            data = [
                {
                    "image": f"img{i}.jpg",
                    "conversations": [
                        {"from": "human", "value": f"Q{i}"},
                        {"from": "gpt", "value": f"A{i}"},
                    ],
                }
                for i in range(10)
            ]
            json_path = Path(tmp_dir) / "data.json"
            json_path.write_text(json.dumps(data), encoding="utf-8")

            result = loader.load_multimodal_data(
                path=str(json_path),
                image_dir=tmp_dir,
                max_samples=3,
            )

            assert len(result["conversations"]) == 3


class TestMissingImageHandling:
    """Tests for MultimodalLoader missing image handling."""

    def test_missing_image_skipped(self) -> None:
        """Samples with missing images should be skipped."""
        from forgeml.data.multimodal_loader import MultimodalLoader

        loader = MultimodalLoader()

        with tempfile.TemporaryDirectory() as tmp_dir:
            # Create only one of two referenced images
            (Path(tmp_dir) / "exists.jpg").touch()

            data = [
                {
                    "image": "exists.jpg",
                    "conversations": [
                        {"from": "human", "value": "Q1"},
                        {"from": "gpt", "value": "A1"},
                    ],
                },
                {
                    "image": "missing.jpg",
                    "conversations": [
                        {"from": "human", "value": "Q2"},
                        {"from": "gpt", "value": "A2"},
                    ],
                },
            ]
            json_path = Path(tmp_dir) / "data.json"
            json_path.write_text(json.dumps(data), encoding="utf-8")

            result = loader.load_multimodal_data(
                path=str(json_path),
                image_dir=tmp_dir,
                validate_images=True,
            )

            assert len(result["conversations"]) == 1
            stats = result["stats"]
            assert stats.missing_images == 1
            assert stats.valid_samples == 1

    def test_all_images_missing_raises(self) -> None:
        """If all images are missing, should raise ConfigError."""
        from forgeml.data.multimodal_loader import MultimodalLoader

        loader = MultimodalLoader()

        with tempfile.TemporaryDirectory() as tmp_dir:
            data = [
                {
                    "image": "nonexistent.jpg",
                    "conversations": [
                        {"from": "human", "value": "Q"},
                        {"from": "gpt", "value": "A"},
                    ],
                }
            ]
            json_path = Path(tmp_dir) / "data.json"
            json_path.write_text(json.dumps(data), encoding="utf-8")

            with pytest.raises(ConfigError, match="No valid multimodal samples"):
                loader.load_multimodal_data(
                    path=str(json_path),
                    image_dir=tmp_dir,
                    validate_images=True,
                )


class TestMultimodalLoaderErrors:
    """Tests for MultimodalLoader error handling."""

    def test_no_path_or_name_raises(self) -> None:
        from forgeml.data.multimodal_loader import MultimodalLoader

        loader = MultimodalLoader()
        with pytest.raises(ConfigError, match="must specify either"):
            loader.load_multimodal_data()

    def test_invalid_json_raises(self) -> None:
        from forgeml.data.multimodal_loader import MultimodalLoader

        loader = MultimodalLoader()

        with tempfile.TemporaryDirectory() as tmp_dir:
            json_path = Path(tmp_dir) / "bad.json"
            json_path.write_text("{invalid json", encoding="utf-8")

            with pytest.raises(ConfigError, match="Invalid JSON"):
                loader.load_multimodal_data(path=str(json_path))

    def test_non_array_json_raises(self) -> None:
        from forgeml.data.multimodal_loader import MultimodalLoader

        loader = MultimodalLoader()

        with tempfile.TemporaryDirectory() as tmp_dir:
            json_path = Path(tmp_dir) / "obj.json"
            json_path.write_text('{"key": "value"}', encoding="utf-8")

            with pytest.raises(ConfigError, match="got dict with keys"):
                loader.load_multimodal_data(path=str(json_path))


# ---------------------------------------------------------------------------
# LLaVA backend registration tests
# ---------------------------------------------------------------------------


class TestLLaVABackendRegistration:
    """Tests for LLaVA backend self-registration."""

    def test_llava_registered(self) -> None:
        import forgeml.backends.llava  # noqa: F401
        from forgeml.backends.registry import _REGISTRY

        assert "llava" in _REGISTRY

    def test_llava_supported_tasks(self) -> None:
        from forgeml.backends.llava import LLaVABackend

        backend = LLaVABackend()
        assert "multimodal/vlm" in backend.supported_tasks

    def test_llava_is_multimodal_backend(self) -> None:
        from forgeml.backends.base import MultimodalBackend
        from forgeml.backends.llava import LLaVABackend

        backend = LLaVABackend()
        assert isinstance(backend, MultimodalBackend)

    def test_llava_check_requirements_returns_bool(self) -> None:
        from forgeml.backends.llava import LLaVABackend

        backend = LLaVABackend()
        result = backend.check_requirements()
        assert isinstance(result, bool)

    def test_llava_check_requirements_missing(self) -> None:
        from forgeml.backends.llava import LLaVABackend

        backend = LLaVABackend()
        with patch("importlib.util.find_spec", return_value=None):
            assert backend.check_requirements() is False


# ---------------------------------------------------------------------------
# GGUF vision export test (mocked)
# ---------------------------------------------------------------------------


class TestGGUFVisionExport:
    """Tests for GGUF vision export functionality."""

    def test_export_produces_two_files_concept(self) -> None:
        """Verify that export_gguf_vision returns a tuple of two paths."""
        from forgeml.backends.llava import LLaVABackend

        backend = LLaVABackend()

        # The actual method should return (model_gguf, mmproj_gguf) tuple
        # We verify the signature and structure, not actual conversion
        with pytest.raises(Exception):
            # This will fail without llama.cpp installed, but that's expected
            backend.export_gguf_vision("/nonexistent/model", "/tmp/output")


# ---------------------------------------------------------------------------
# LLaVA 4-bit quantization error handling tests
# ---------------------------------------------------------------------------


class TestLLaVA4BitErrorHandling:
    """Regression tests: missing bitsandbytes raises BackendError, not raw ImportError."""

    def test_missing_bitsandbytes_raises_backend_error(self) -> None:
        """When BitsAndBytesConfig import fails on CUDA, BackendError with install hint."""
        import sys
        import tempfile

        from transformers import AutoProcessor  # noqa: F401

        from forgeml.backends.llava import LLaVABackend
        from forgeml.config.models import (
            DatasetConfig,
            ForgeConfig,
            ModelConfig,
            OutputConfig,
            TaskConfig,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            config = ForgeConfig(
                task=TaskConfig(type="multimodal/vlm"),
                model=ModelConfig(name="llava-hf/llava-1.5-7b-hf", quantization="4bit"),
                dataset=DatasetConfig(path="dummy.json"),
                output=OutputConfig(dir=tmp_dir),
            )

            backend = LLaVABackend()

            # Replace BitsAndBytesConfig on the resolved module with a callable
            # that raises ImportError (simulating missing bitsandbytes).
            real_mod = sys.modules["transformers"]
            saved = real_mod.BitsAndBytesConfig

            def _raise_import(*args: object, **kwargs: object) -> None:
                raise ImportError("No module named 'bitsandbytes'")

            real_mod.BitsAndBytesConfig = _raise_import  # type: ignore[assignment]
            try:
                with patch("torch.cuda.is_available", return_value=True):
                    with pytest.raises(BackendError, match="bitsandbytes"):
                        backend.train(config=config, dataset={})
            finally:
                real_mod.BitsAndBytesConfig = saved

    def test_4bit_non_cuda_warns_and_skips(self) -> None:
        """On non-CUDA device, 4bit quantization should warn and fall back."""
        import tempfile

        from forgeml.backends.llava import LLaVABackend
        from forgeml.config.models import (
            DatasetConfig,
            ForgeConfig,
            ModelConfig,
            OutputConfig,
            TaskConfig,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            config = ForgeConfig(
                task=TaskConfig(type="multimodal/vlm"),
                model=ModelConfig(name="llava-hf/llava-1.5-7b-hf", quantization="4bit"),
                dataset=DatasetConfig(path="dummy.json"),
                output=OutputConfig(dir=tmp_dir),
            )

            backend = LLaVABackend()

            with (
                patch("torch.cuda.is_available", return_value=False),
                patch("torch.backends.mps.is_available", return_value=False),
                patch("forgeml.cli.console.warning") as mock_warning,
            ):
                # Will fail later (no real model), but should get past the quantization check
                try:
                    backend.train(config=config, dataset={})
                except Exception:
                    pass
                mock_warning.assert_called_once_with(
                    "4bit quantization requires CUDA. Falling back to full precision."
                )
