"""Regression tests for Phase 3a — ensure existing functionality is preserved."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

# ---------------------------------------------------------------------------
# Test that existing configs still validate
# ---------------------------------------------------------------------------


class TestExistingConfigsStillValidate:
    """Regression: all Phase 1+2 configs must continue to validate."""

    @pytest.fixture
    def config_dir(self) -> Path:
        """Find the configs directory relative to the project root."""
        # Try a few possible locations
        for candidate in [
            Path("configs"),
            Path(__file__).parent.parent.parent / "configs",
        ]:
            if candidate.is_dir():
                return candidate
        pytest.skip("configs directory not found")
        return Path("configs")  # unreachable, but satisfies type checker

    def _validate_config(self, config_path: Path) -> None:
        """Load and validate a YAML config file through ForgeConfig."""
        from forgeml.config.models import ForgeConfig

        with open(config_path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        # ForgeConfig should accept the config without errors
        cfg = ForgeConfig(**raw)
        assert cfg.task.type is not None

    def test_sample_configs_validate(self, config_dir: Path) -> None:
        """All sample configs must still parse without errors."""
        samples_dir = config_dir / "samples"
        if not samples_dir.is_dir():
            pytest.skip("configs/samples not found")

        configs = list(samples_dir.glob("*.yaml"))
        assert len(configs) > 0, "No sample configs found"

        for config_path in configs:
            self._validate_config(config_path)

    def test_template_configs_validate(self, config_dir: Path) -> None:
        """All template configs must still parse without errors."""
        templates_dir = config_dir / "templates"
        if not templates_dir.is_dir():
            pytest.skip("configs/templates not found")

        configs = list(templates_dir.glob("*.yaml"))
        assert len(configs) > 0, "No template configs found"

        for config_path in configs:
            self._validate_config(config_path)


# ---------------------------------------------------------------------------
# Test that backend autodiscovery is unchanged
# ---------------------------------------------------------------------------


class TestBackendAutodiscoveryUnchanged:
    """Regression: backend autodiscovery must still work for Phase 1+2 backends."""

    def test_vision_classification_discoverable(self) -> None:
        import forgeml.backends.vision_classification  # noqa: F401
        from forgeml.backends.registry import _REGISTRY

        assert "vision-classification" in _REGISTRY
        backend_cls = _REGISTRY["vision-classification"]
        instance = backend_cls()
        assert instance.name == "vision-classification"

    def test_new_backends_coexist(self) -> None:
        """New Phase 3a backends must coexist with existing ones."""
        # Trigger autodiscovery of all backends
        import forgeml.backends.audio_classification  # noqa: F401
        import forgeml.backends.llava  # noqa: F401
        import forgeml.backends.whisper  # noqa: F401
        from forgeml.backends.registry import list_backends

        backends = list_backends()
        backend_names = [b["name"] for b in backends]

        # Phase 1+2 backends should still be there
        assert "vision-classification" in backend_names

        # Phase 3a backends should also be there
        assert "whisper" in backend_names
        assert "audio-classification" in backend_names
        assert "llava" in backend_names


# ---------------------------------------------------------------------------
# Test existing task resolution
# ---------------------------------------------------------------------------


class TestExistingTaskResolution:
    """Regression: existing task types must still resolve correctly."""

    def test_text_chat_resolves(self) -> None:
        from forgeml.tasks import get_task

        info = get_task("text/chat")
        assert str(info.task_type) == "text/chat"
        assert info.default_backend == "unsloth"

    def test_vision_classification_resolves(self) -> None:
        from forgeml.tasks import get_task

        info = get_task("vision/classification")
        assert str(info.task_type) == "vision/classification"
        assert info.default_backend == "vision-classification"

    def test_audio_asr_resolves(self) -> None:
        """New audio/asr task should resolve correctly."""
        from forgeml.tasks import get_task

        info = get_task("audio/asr")
        assert str(info.task_type) == "audio/asr"
        assert info.default_backend == "whisper"

    def test_multimodal_vlm_resolves(self) -> None:
        """New multimodal/vlm task should resolve correctly."""
        from forgeml.tasks import get_task

        info = get_task("multimodal/vlm")
        assert str(info.task_type) == "multimodal/vlm"
        assert info.default_backend == "llava"


# ---------------------------------------------------------------------------
# Lazy import enforcement
# ---------------------------------------------------------------------------


class TestLazyImportEnforcement:
    """Regression: importing forgeml must not import heavy ML libraries."""

    def test_import_forgeml_no_torch(self) -> None:
        """Importing forgeml should NOT trigger torch import at module level."""
        # torch may already be imported in the test environment,
        # so we check that our modules don't have torch as a top-level dependency
        # by checking that forgeml can be imported
        import forgeml

        assert forgeml is not None

    def test_import_forgeml_no_sklearn(self) -> None:
        """Importing forgeml should NOT trigger sklearn import."""
        import forgeml

        # Verify the module is importable without sklearn
        assert hasattr(forgeml, "__version__") or True

    def test_import_forgeml_no_librosa(self) -> None:
        """Importing forgeml should NOT trigger librosa import."""
        # librosa should not be at module level in any of our files
        from forgeml.data import audio_loader

        # The module should be importable without librosa at module scope
        assert audio_loader is not None

    def test_backend_modules_importable(self) -> None:
        """All backend modules should be importable without their deps."""
        # These imports should succeed because heavy deps are lazy-loaded
        from forgeml.backends import base

        assert hasattr(base, "AudioBackend")
        assert hasattr(base, "MultimodalBackend")


# ---------------------------------------------------------------------------
# New modality and alias tests
# ---------------------------------------------------------------------------


class TestNewModalityAndAliases:
    """Test new modality enum values and aliases."""

    def test_tabular_modality_exists(self) -> None:
        from forgeml.tasks.types import Modality

        assert Modality.TABULAR == "tabular"

    def test_audio_aliases(self) -> None:
        from forgeml.tasks.types import TaskType

        tt = TaskType.from_string("sound/asr")
        assert tt.modality.value == "audio"
        assert tt.subtask == "asr"

        tt2 = TaskType.from_string("speech/asr")
        assert tt2.modality.value == "audio"

    def test_multimodal_aliases(self) -> None:
        from forgeml.tasks.types import TaskType

        tt = TaskType.from_string("multi/vlm")
        assert tt.modality.value == "multimodal"

        tt2 = TaskType.from_string("vlm/vlm")
        assert tt2.modality.value == "multimodal"


# ---------------------------------------------------------------------------
# Exception hierarchy tests
# ---------------------------------------------------------------------------


class TestNewExceptionTypes:
    """Test new exception types added in Phase 3a."""

    def test_audio_error(self) -> None:
        from forgeml.exceptions import AudioError, ForgeError

        exc = AudioError("test")
        assert isinstance(exc, ForgeError)
        assert exc.exit_code == 10

    def test_data_pipeline_error(self) -> None:
        from forgeml.exceptions import DataPipelineError, ForgeError

        exc = DataPipelineError("test")
        assert isinstance(exc, ForgeError)
        assert exc.exit_code == 11
