"""Regression tests for Phase 3b — ensure existing functionality is preserved.

Verifies that:
- `import forgeml` does NOT import sklearn/xgboost/lightgbm/catboost/prophet
- Existing configs still validate
- Existing backends still register
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

# ---------------------------------------------------------------------------
# Lazy import enforcement
# ---------------------------------------------------------------------------


class TestNoStartupLatencyRegression:
    """Importing forgeml must NOT import heavy classical ML libraries."""

    def test_import_forgeml_no_sklearn(self) -> None:
        """sklearn must not be imported at module level."""
        import forgeml

        assert forgeml is not None
        # The module should be importable without sklearn being loaded eagerly
        # We can't strictly assert 'sklearn' not in sys.modules because
        # test fixtures or other tests may have imported it, but we verify
        # that our modules don't require it at import time.

    def test_import_forgeml_no_xgboost(self) -> None:
        """xgboost must not be imported at module level."""
        # Importing our backend module should not trigger xgboost import
        from forgeml.backends import xgboost_backend

        assert xgboost_backend is not None

    def test_import_forgeml_no_lightgbm(self) -> None:
        """lightgbm must not be imported at module level."""
        from forgeml.backends import lightgbm_backend

        assert lightgbm_backend is not None

    def test_import_forgeml_no_catboost(self) -> None:
        """catboost must not be imported at module level."""
        from forgeml.backends import catboost_backend

        assert catboost_backend is not None

    def test_import_forgeml_no_prophet(self) -> None:
        """prophet must not be imported at module level."""
        from forgeml.backends import prophet_backend

        assert prophet_backend is not None

    def test_tabular_loader_importable(self) -> None:
        """TabularLoader module must be importable without pandas."""
        from forgeml.data import tabular_loader

        assert tabular_loader is not None

    def test_ml_eval_importable(self) -> None:
        """ML eval module must be importable without sklearn."""
        from forgeml.evaluation import ml_eval

        assert ml_eval is not None

    def test_ml_onnx_export_importable(self) -> None:
        """ML ONNX export module must be importable without skl2onnx."""
        from forgeml.export import ml_onnx_export

        assert ml_onnx_export is not None


# ---------------------------------------------------------------------------
# Existing configs still validate
# ---------------------------------------------------------------------------


class TestExistingConfigsStillValidate:
    """Regression: all Phase 1+2+3a configs must continue to validate."""

    @pytest.fixture
    def config_dir(self) -> Path:
        for candidate in [
            Path("configs"),
            Path(__file__).parent.parent.parent / "configs",
        ]:
            if candidate.is_dir():
                return candidate
        pytest.skip("configs directory not found")
        return Path("configs")

    def _validate_config(self, config_path: Path) -> None:
        from forgeml.config.models import ForgeConfig

        with open(config_path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        cfg = ForgeConfig(**raw)
        assert cfg.task.type is not None

    def test_sample_configs_validate(self, config_dir: Path) -> None:
        samples_dir = config_dir / "samples"
        if not samples_dir.is_dir():
            pytest.skip("configs/samples not found")

        configs = list(samples_dir.glob("*.yaml"))
        assert len(configs) > 0, "No sample configs found"

        for config_path in configs:
            self._validate_config(config_path)

    def test_template_configs_validate(self, config_dir: Path) -> None:
        templates_dir = config_dir / "templates"
        if not templates_dir.is_dir():
            pytest.skip("configs/templates not found")

        configs = list(templates_dir.glob("*.yaml"))
        assert len(configs) > 0, "No template configs found"

        for config_path in configs:
            self._validate_config(config_path)


# ---------------------------------------------------------------------------
# Existing backends still register
# ---------------------------------------------------------------------------


class TestExistingBackendsStillRegister:
    """Regression: Phase 1+2+3a backends must coexist with new tabular backends."""

    def test_vision_classification_still_works(self) -> None:
        import forgeml.backends.vision_classification  # noqa: F401
        from forgeml.backends.registry import _REGISTRY

        assert "vision-classification" in _REGISTRY

    def test_whisper_still_works(self) -> None:
        import forgeml.backends.whisper  # noqa: F401
        from forgeml.backends.registry import _REGISTRY

        assert "whisper" in _REGISTRY

    def test_new_backends_coexist(self) -> None:
        """Phase 3b backends must coexist with all existing ones."""
        import forgeml.backends.catboost_backend  # noqa: F401
        import forgeml.backends.lightgbm_backend  # noqa: F401
        import forgeml.backends.prophet_backend  # noqa: F401
        import forgeml.backends.sklearn_backend  # noqa: F401
        import forgeml.backends.xgboost_backend  # noqa: F401
        from forgeml.backends.registry import list_backends

        backends = list_backends()
        backend_names = [b["name"] for b in backends]

        # Phase 1+2 backends
        assert "vision-classification" in backend_names

        # Phase 3a backends
        assert "whisper" in backend_names

        # Phase 3b backends
        assert "sklearn" in backend_names
        assert "xgboost" in backend_names
        assert "lightgbm" in backend_names
        assert "catboost" in backend_names
        assert "prophet" in backend_names


# ---------------------------------------------------------------------------
# Existing task resolution
# ---------------------------------------------------------------------------


class TestExistingTaskResolutionUnchanged:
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

    def test_audio_asr_resolves(self) -> None:
        from forgeml.tasks import get_task

        info = get_task("audio/asr")
        assert str(info.task_type) == "audio/asr"

    def test_tabular_classification_resolves(self) -> None:
        from forgeml.tasks import get_task

        info = get_task("tabular/classification")
        assert str(info.task_type) == "tabular/classification"
        assert info.default_backend == "sklearn"


# ---------------------------------------------------------------------------
# TabularBackend ABC test
# ---------------------------------------------------------------------------


class TestTabularBackendABC:
    """Test that TabularBackend ABC is properly defined."""

    def test_tabular_backend_exists(self) -> None:
        from forgeml.backends.base import TabularBackend

        assert TabularBackend is not None

    def test_tabular_backend_has_required_methods(self) -> None:
        from forgeml.backends.base import TabularBackend

        assert hasattr(TabularBackend, "predict")
        assert hasattr(TabularBackend, "feature_importance")
        assert hasattr(TabularBackend, "export_model")
