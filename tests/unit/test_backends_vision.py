"""Unit tests for Phase 2b vision backends (Tasks #60, #65)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from forgeml.backends.base import BaseBackend, LLMBackend, VisionBackend
from forgeml.exceptions import BackendError

# ---------------------------------------------------------------------------
# VisionClassificationBackend tests (Task #60)
# ---------------------------------------------------------------------------


class TestVisionClassificationBackend:
    """Tests for the VisionClassificationBackend."""

    def test_name(self) -> None:
        from forgeml.backends.vision_classification import VisionClassificationBackend

        backend = VisionClassificationBackend()
        assert backend.name == "vision-classification"

    def test_supported_tasks(self) -> None:
        from forgeml.backends.vision_classification import VisionClassificationBackend

        backend = VisionClassificationBackend()
        assert "vision/classification" in backend.supported_tasks

    def test_supported_tasks_no_text(self) -> None:
        from forgeml.backends.vision_classification import VisionClassificationBackend

        backend = VisionClassificationBackend()
        assert "text/chat" not in backend.supported_tasks
        assert "text/instruction" not in backend.supported_tasks

    def test_check_requirements_returns_bool(self) -> None:
        from forgeml.backends.vision_classification import VisionClassificationBackend

        backend = VisionClassificationBackend()
        result = backend.check_requirements()
        assert isinstance(result, bool)

    def test_check_requirements_all_present(self) -> None:
        from forgeml.backends.vision_classification import VisionClassificationBackend

        backend = VisionClassificationBackend()
        with patch("importlib.util.find_spec", return_value=MagicMock()):
            assert backend.check_requirements() is True

    def test_check_requirements_missing(self) -> None:
        from forgeml.backends.vision_classification import VisionClassificationBackend

        backend = VisionClassificationBackend()
        with patch("importlib.util.find_spec", return_value=None):
            assert backend.check_requirements() is False

    def test_is_vision_backend(self) -> None:
        from forgeml.backends.vision_classification import VisionClassificationBackend

        backend = VisionClassificationBackend()
        assert isinstance(backend, VisionBackend)
        assert isinstance(backend, BaseBackend)

    def test_is_not_llm_backend(self) -> None:
        from forgeml.backends.vision_classification import VisionClassificationBackend

        backend = VisionClassificationBackend()
        assert not isinstance(backend, LLMBackend)

    def test_export_onnx_exists(self) -> None:
        from forgeml.backends.vision_classification import VisionClassificationBackend

        backend = VisionClassificationBackend()
        assert hasattr(backend, "export_onnx")
        assert callable(backend.export_onnx)

    def test_estimate_resources(self) -> None:
        from forgeml.backends.vision_classification import VisionClassificationBackend

        backend = VisionClassificationBackend()
        config = MagicMock()
        config.training.batch_size = 32
        resources = backend.estimate_resources(config)
        assert "vram_mb" in resources
        assert "disk_mb" in resources
        assert resources["vram_mb"] > 0


# ---------------------------------------------------------------------------
# UltralyticsBackend tests (Task #60)
# ---------------------------------------------------------------------------


class TestUltralyticsBackend:
    """Tests for the UltralyticsBackend."""

    def test_name(self) -> None:
        from forgeml.backends.ultralytics import UltralyticsBackend

        backend = UltralyticsBackend()
        assert backend.name == "ultralytics"

    def test_supported_tasks(self) -> None:
        from forgeml.backends.ultralytics import UltralyticsBackend

        backend = UltralyticsBackend()
        assert "vision/object_detection" in backend.supported_tasks

    def test_supported_tasks_no_text(self) -> None:
        from forgeml.backends.ultralytics import UltralyticsBackend

        backend = UltralyticsBackend()
        assert "text/chat" not in backend.supported_tasks
        assert "text/instruction" not in backend.supported_tasks

    def test_check_requirements_returns_bool(self) -> None:
        from forgeml.backends.ultralytics import UltralyticsBackend

        backend = UltralyticsBackend()
        result = backend.check_requirements()
        assert isinstance(result, bool)

    def test_check_requirements_all_present(self) -> None:
        from forgeml.backends.ultralytics import UltralyticsBackend

        backend = UltralyticsBackend()
        with patch("importlib.util.find_spec", return_value=MagicMock()):
            assert backend.check_requirements() is True

    def test_check_requirements_missing(self) -> None:
        from forgeml.backends.ultralytics import UltralyticsBackend

        backend = UltralyticsBackend()
        with patch("importlib.util.find_spec", return_value=None):
            assert backend.check_requirements() is False

    def test_is_vision_backend(self) -> None:
        from forgeml.backends.ultralytics import UltralyticsBackend

        backend = UltralyticsBackend()
        assert isinstance(backend, VisionBackend)
        assert isinstance(backend, BaseBackend)

    def test_is_not_llm_backend(self) -> None:
        from forgeml.backends.ultralytics import UltralyticsBackend

        backend = UltralyticsBackend()
        assert not isinstance(backend, LLMBackend)

    def test_export_onnx_exists(self) -> None:
        from forgeml.backends.ultralytics import UltralyticsBackend

        backend = UltralyticsBackend()
        assert hasattr(backend, "export_onnx")
        assert callable(backend.export_onnx)

    def test_estimate_resources(self) -> None:
        from forgeml.backends.ultralytics import UltralyticsBackend

        backend = UltralyticsBackend()
        config = MagicMock()
        config.training.batch_size = 16
        resources = backend.estimate_resources(config)
        assert "vram_mb" in resources
        assert "disk_mb" in resources
        assert resources["vram_mb"] > 0


# ---------------------------------------------------------------------------
# DiffusersBackend tests (Task #60)
# ---------------------------------------------------------------------------


class TestDiffusersBackend:
    """Tests for the DiffusersBackend."""

    def test_name(self) -> None:
        from forgeml.backends.diffusers import DiffusersBackend

        backend = DiffusersBackend()
        assert backend.name == "diffusers"

    def test_supported_tasks(self) -> None:
        from forgeml.backends.diffusers import DiffusersBackend

        backend = DiffusersBackend()
        assert "vision/generation" in backend.supported_tasks

    def test_supported_tasks_no_text(self) -> None:
        from forgeml.backends.diffusers import DiffusersBackend

        backend = DiffusersBackend()
        assert "text/chat" not in backend.supported_tasks
        assert "text/instruction" not in backend.supported_tasks

    def test_check_requirements_returns_bool(self) -> None:
        from forgeml.backends.diffusers import DiffusersBackend

        backend = DiffusersBackend()
        result = backend.check_requirements()
        assert isinstance(result, bool)

    def test_check_requirements_all_present(self) -> None:
        from forgeml.backends.diffusers import DiffusersBackend

        backend = DiffusersBackend()
        with patch("importlib.util.find_spec", return_value=MagicMock()):
            assert backend.check_requirements() is True

    def test_check_requirements_missing(self) -> None:
        from forgeml.backends.diffusers import DiffusersBackend

        backend = DiffusersBackend()
        with patch("importlib.util.find_spec", return_value=None):
            assert backend.check_requirements() is False

    def test_is_vision_backend(self) -> None:
        from forgeml.backends.diffusers import DiffusersBackend

        backend = DiffusersBackend()
        assert isinstance(backend, VisionBackend)
        assert isinstance(backend, BaseBackend)

    def test_is_not_llm_backend(self) -> None:
        from forgeml.backends.diffusers import DiffusersBackend

        backend = DiffusersBackend()
        assert not isinstance(backend, LLMBackend)

    def test_export_onnx_exists(self) -> None:
        from forgeml.backends.diffusers import DiffusersBackend

        backend = DiffusersBackend()
        assert hasattr(backend, "export_onnx")
        assert callable(backend.export_onnx)

    def test_estimate_resources_with_lora(self) -> None:
        from forgeml.backends.diffusers import DiffusersBackend

        backend = DiffusersBackend()
        config = MagicMock()
        config.lora.enabled = True
        config.training.batch_size = 1
        resources = backend.estimate_resources(config)
        assert resources["vram_mb"] > 0
        assert resources["disk_mb"] > 0

    def test_estimate_resources_without_lora(self) -> None:
        from forgeml.backends.diffusers import DiffusersBackend

        backend = DiffusersBackend()
        config = MagicMock()
        config.lora.enabled = False
        config.training.batch_size = 1
        resources = backend.estimate_resources(config)
        assert resources["vram_mb"] > 0


# ---------------------------------------------------------------------------
# AGPL-3.0 license warning test (Task #65)
# ---------------------------------------------------------------------------


class TestUltralyticsAGPLWarning:
    """Verify the Ultralytics backend has the AGPL-3.0 license warning."""

    def test_agpl_warning_string_exists(self) -> None:
        from forgeml.backends.ultralytics import _AGPL_WARNING

        assert "AGPL-3.0" in _AGPL_WARNING
        assert "license" in _AGPL_WARNING.lower()

    def test_agpl_warning_function_exists(self) -> None:
        from forgeml.backends.ultralytics import _show_agpl_warning

        assert callable(_show_agpl_warning)

    def test_agpl_warning_mentions_commercial(self) -> None:
        from forgeml.backends.ultralytics import _AGPL_WARNING

        assert "commercial" in _AGPL_WARNING.lower()

    def test_agpl_warning_mentions_source_code(self) -> None:
        from forgeml.backends.ultralytics import _AGPL_WARNING

        assert "source code" in _AGPL_WARNING.lower()


# ---------------------------------------------------------------------------
# Backend error message tests — Rich markup escaping + modality hints
# ---------------------------------------------------------------------------


class TestBackendErrorMessages:
    """Verify get_for_task() error messages contain correct install hints."""

    def test_backend_error_suggests_vision_install(self) -> None:
        from forgeml.backends.registry import _clear_registry, _discover_backends

        _clear_registry()
        # No backends registered → guaranteed BackendError
        # Message contains Rich-escaped brackets: forgeml\[vision]
        with pytest.raises(BackendError, match=r"forgeml\\\[vision\]"):
            from forgeml.backends.registry import get_for_task

            get_for_task("vision/classification")
        # Restore registry for other tests
        _discover_backends()

    def test_backend_error_suggests_ultralytics_install(self) -> None:
        from forgeml.backends.registry import _clear_registry, _discover_backends

        _clear_registry()
        with pytest.raises(BackendError, match=r"forgeml\\\[ultralytics\]"):
            from forgeml.backends.registry import get_for_task

            get_for_task("vision/object_detection")
        _discover_backends()
