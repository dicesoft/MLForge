"""Unit tests for training backends (mocked heavy imports)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from forgeml.backends.base import BaseBackend, LLMBackend
from forgeml.backends.callbacks import DefaultTrainingCallback, TrainingCallback
from forgeml.backends.result import TrainResult


# --- TrainResult tests ---


class TestTrainResult:
    def test_create_basic(self) -> None:
        result = TrainResult(model_path="/tmp/model")
        assert result.model_path == "/tmp/model"
        assert result.metrics == {}
        assert result.run_id == ""
        assert result.artifacts == []
        assert result.duration_seconds == 0.0
        assert result.checkpoint_path is None

    def test_create_full(self) -> None:
        result = TrainResult(
            model_path="/tmp/model",
            metrics={"loss": 0.5, "accuracy": 0.9},
            run_id="abc123",
            artifacts=["/tmp/model/logs"],
            duration_seconds=120.5,
            checkpoint_path="/tmp/model/checkpoint",
        )
        assert result.model_path == "/tmp/model"
        assert result.metrics["loss"] == 0.5
        assert result.run_id == "abc123"
        assert len(result.artifacts) == 1
        assert result.duration_seconds == 120.5
        assert result.checkpoint_path == "/tmp/model/checkpoint"


# --- Callbacks tests ---


class TestDefaultTrainingCallback:
    def test_implements_protocol(self) -> None:
        cb = DefaultTrainingCallback()
        assert isinstance(cb, TrainingCallback)

    def test_noop_methods(self) -> None:
        cb = DefaultTrainingCallback()
        cb.on_train_begin()
        cb.on_step(step=1, loss=0.5)
        cb.on_epoch_end(epoch=1, metrics={"loss": 0.5})
        cb.on_log(metrics={"loss": 0.5})
        cb.on_save(path="/tmp/checkpoint")


# --- Backend registry tests ---


class TestBackendRegistry:
    def setup_method(self) -> None:
        from forgeml.backends.registry import _clear_registry

        _clear_registry()

    def teardown_method(self) -> None:
        from forgeml.backends.registry import _clear_registry, _discover_backends

        _clear_registry()
        _discover_backends()

    def test_register_and_get(self) -> None:
        from forgeml.backends.registry import get_backend, register_backend

        class MockBackend(LLMBackend):
            @property
            def name(self) -> str:
                return "mock"

            @property
            def supported_tasks(self) -> list[str]:
                return ["text/chat"]

            def check_requirements(self) -> bool:
                return True

            def train(self, config, dataset, callbacks=None):
                return TrainResult(model_path="/tmp/mock")

            def merge_lora(self, model_path, output_path):
                return output_path

            def get_tokenizer(self, config):
                return MagicMock()

        register_backend("mock", MockBackend)
        backend = get_backend("mock")
        assert backend.name == "mock"
        assert "text/chat" in backend.supported_tasks

    def test_get_unknown_backend(self) -> None:
        from forgeml.backends.registry import get_backend
        from forgeml.exceptions import BackendError

        with pytest.raises(BackendError, match="Unknown backend"):
            get_backend("nonexistent")

    def test_list_backends_empty(self) -> None:
        from forgeml.backends.registry import list_backends

        result = list_backends()
        assert isinstance(result, list)

    def test_register_backend_unavailable(self) -> None:
        from forgeml.backends.registry import get_backend, register_backend
        from forgeml.exceptions import BackendError

        class UnavailableBackend(LLMBackend):
            @property
            def name(self) -> str:
                return "unavail"

            @property
            def supported_tasks(self) -> list[str]:
                return ["text/chat"]

            def check_requirements(self) -> bool:
                return False

            def train(self, config, dataset, callbacks=None):
                return TrainResult(model_path="")

            def merge_lora(self, model_path, output_path):
                return output_path

            def get_tokenizer(self, config):
                return None

        register_backend("unavail", UnavailableBackend)
        with pytest.raises(BackendError, match="requirements not met"):
            get_backend("unavail")

    def test_get_for_task_no_backend(self) -> None:
        from forgeml.backends.registry import get_for_task
        from forgeml.exceptions import BackendError

        with pytest.raises(BackendError, match="No available backend"):
            get_for_task("text/chat")

    def test_get_for_task_with_available_backend(self) -> None:
        from forgeml.backends.registry import get_for_task, register_backend

        class AvailableBackend(LLMBackend):
            @property
            def name(self) -> str:
                return "avail"

            @property
            def supported_tasks(self) -> list[str]:
                return ["text/chat", "text/instruction"]

            def check_requirements(self) -> bool:
                return True

            def train(self, config, dataset, callbacks=None):
                return TrainResult(model_path="/tmp/avail")

            def merge_lora(self, model_path, output_path):
                return output_path

            def get_tokenizer(self, config):
                return MagicMock()

        register_backend("trl", AvailableBackend)
        backend = get_for_task("text/chat")
        assert backend.name == "avail"


# --- Unsloth backend tests (mocked) ---


class TestUnslothBackend:
    def test_name(self) -> None:
        from forgeml.backends.unsloth import UnslothBackend

        backend = UnslothBackend()
        assert backend.name == "unsloth"

    def test_supported_tasks(self) -> None:
        from forgeml.backends.unsloth import UnslothBackend

        backend = UnslothBackend()
        assert "text/chat" in backend.supported_tasks
        assert "text/instruction" in backend.supported_tasks

    def test_check_requirements_missing_import(self) -> None:
        from forgeml.backends.unsloth import UnslothBackend

        backend = UnslothBackend()
        # Without unsloth installed, should return False
        available = backend.check_requirements()
        # This will depend on environment; just ensure it doesn't crash
        assert isinstance(available, bool)


# --- TRL backend tests (mocked) ---


class TestTRLSFTBackend:
    def test_name(self) -> None:
        from forgeml.backends.trl import TRLSFTBackend

        backend = TRLSFTBackend()
        assert backend.name == "trl"

    def test_supported_tasks(self) -> None:
        from forgeml.backends.trl import TRLSFTBackend

        backend = TRLSFTBackend()
        assert "text/chat" in backend.supported_tasks
        assert "text/instruction" in backend.supported_tasks
        assert "text/completion" in backend.supported_tasks

    def test_check_requirements(self) -> None:
        from forgeml.backends.trl import TRLSFTBackend

        backend = TRLSFTBackend()
        available = backend.check_requirements()
        assert isinstance(available, bool)


class TestTRLDPOBackend:
    def test_name(self) -> None:
        from forgeml.backends.trl import TRLDPOBackend

        backend = TRLDPOBackend()
        assert backend.name == "trl-dpo"

    def test_supported_tasks(self) -> None:
        from forgeml.backends.trl import TRLDPOBackend

        backend = TRLDPOBackend()
        assert "text/dpo" in backend.supported_tasks

    def test_check_requirements(self) -> None:
        from forgeml.backends.trl import TRLDPOBackend

        backend = TRLDPOBackend()
        available = backend.check_requirements()
        assert isinstance(available, bool)
