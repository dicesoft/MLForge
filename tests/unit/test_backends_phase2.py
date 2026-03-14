"""Unit tests for Phase 2a training backends (mocked heavy imports)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# TRLPPOBackend tests (Task #38)
# ---------------------------------------------------------------------------


class TestTRLPPOBackend:
    """Tests for the TRL PPO backend."""

    def test_name(self) -> None:
        from forgeml.backends.trl_rl import TRLPPOBackend

        backend = TRLPPOBackend()
        assert backend.name == "trl-ppo"

    def test_supported_tasks(self) -> None:
        from forgeml.backends.trl_rl import TRLPPOBackend

        backend = TRLPPOBackend()
        assert "text/rlhf" in backend.supported_tasks

    def test_check_requirements_returns_bool(self) -> None:
        from forgeml.backends.trl_rl import TRLPPOBackend

        backend = TRLPPOBackend()
        result = backend.check_requirements()
        assert isinstance(result, bool)

    def test_check_requirements_checks_torch_transformers_trl(self) -> None:
        from forgeml.backends.trl_rl import TRLPPOBackend

        backend = TRLPPOBackend()
        with patch("importlib.util.find_spec", return_value=None):
            assert backend.check_requirements() is False

    def test_check_requirements_all_present(self) -> None:
        from forgeml.backends.trl_rl import TRLPPOBackend

        backend = TRLPPOBackend()
        with patch("importlib.util.find_spec", return_value=MagicMock()):
            assert backend.check_requirements() is True

    def test_is_llm_backend(self) -> None:
        from forgeml.backends.base import LLMBackend
        from forgeml.backends.trl_rl import TRLPPOBackend

        backend = TRLPPOBackend()
        assert isinstance(backend, LLMBackend)

    def test_train_requires_reward_model(self) -> None:
        from forgeml.backends.trl_rl import TRLPPOBackend
        from forgeml.exceptions import BackendError

        backend = TRLPPOBackend()
        config = MagicMock()
        config.model.reward_model = None

        with pytest.raises(BackendError, match="reward model"):
            backend.train(config, dataset=MagicMock())

    def test_estimate_resources(self) -> None:
        from forgeml.backends.trl_rl import TRLPPOBackend

        backend = TRLPPOBackend()
        config = MagicMock()
        config.model.quantization = "4bit"
        config.training.batch_size = 4
        config.training.max_seq_length = 2048

        resources = backend.estimate_resources(config)
        assert "vram_mb" in resources
        assert "disk_mb" in resources
        assert resources["vram_mb"] > 0


# ---------------------------------------------------------------------------
# TRLKTOBackend tests
# ---------------------------------------------------------------------------


class TestTRLKTOBackend:
    """Tests for the TRL KTO backend."""

    def test_name(self) -> None:
        from forgeml.backends.trl_rl import TRLKTOBackend

        backend = TRLKTOBackend()
        assert backend.name == "trl-kto"

    def test_supported_tasks(self) -> None:
        from forgeml.backends.trl_rl import TRLKTOBackend

        backend = TRLKTOBackend()
        assert "text/kto" in backend.supported_tasks

    def test_check_requirements_returns_bool(self) -> None:
        from forgeml.backends.trl_rl import TRLKTOBackend

        backend = TRLKTOBackend()
        result = backend.check_requirements()
        assert isinstance(result, bool)

    def test_check_requirements_all_present(self) -> None:
        from forgeml.backends.trl_rl import TRLKTOBackend

        backend = TRLKTOBackend()
        with patch("importlib.util.find_spec", return_value=MagicMock()):
            assert backend.check_requirements() is True

    def test_check_requirements_missing(self) -> None:
        from forgeml.backends.trl_rl import TRLKTOBackend

        backend = TRLKTOBackend()
        with patch("importlib.util.find_spec", return_value=None):
            assert backend.check_requirements() is False

    def test_is_llm_backend(self) -> None:
        from forgeml.backends.base import LLMBackend
        from forgeml.backends.trl_rl import TRLKTOBackend

        backend = TRLKTOBackend()
        assert isinstance(backend, LLMBackend)

    def test_estimate_resources(self) -> None:
        from forgeml.backends.trl_rl import TRLKTOBackend

        backend = TRLKTOBackend()
        config = MagicMock()
        config.model.quantization = None
        config.training.batch_size = 4
        config.training.max_seq_length = 2048

        resources = backend.estimate_resources(config)
        assert resources["vram_mb"] > 0


# ---------------------------------------------------------------------------
# TRLORPOBackend tests
# ---------------------------------------------------------------------------


class TestTRLORPOBackend:
    """Tests for the TRL ORPO backend."""

    def test_name(self) -> None:
        from forgeml.backends.trl_rl import TRLORPOBackend

        backend = TRLORPOBackend()
        assert backend.name == "trl-orpo"

    def test_supported_tasks(self) -> None:
        from forgeml.backends.trl_rl import TRLORPOBackend

        backend = TRLORPOBackend()
        assert "text/orpo" in backend.supported_tasks

    def test_check_requirements_returns_bool(self) -> None:
        from forgeml.backends.trl_rl import TRLORPOBackend

        backend = TRLORPOBackend()
        result = backend.check_requirements()
        assert isinstance(result, bool)

    def test_check_requirements_all_present(self) -> None:
        from forgeml.backends.trl_rl import TRLORPOBackend

        backend = TRLORPOBackend()
        with patch("importlib.util.find_spec", return_value=MagicMock()):
            assert backend.check_requirements() is True

    def test_check_requirements_missing(self) -> None:
        from forgeml.backends.trl_rl import TRLORPOBackend

        backend = TRLORPOBackend()
        with patch("importlib.util.find_spec", return_value=None):
            assert backend.check_requirements() is False

    def test_is_llm_backend(self) -> None:
        from forgeml.backends.base import LLMBackend
        from forgeml.backends.trl_rl import TRLORPOBackend

        backend = TRLORPOBackend()
        assert isinstance(backend, LLMBackend)

    def test_estimate_resources(self) -> None:
        from forgeml.backends.trl_rl import TRLORPOBackend

        backend = TRLORPOBackend()
        config = MagicMock()
        config.model.quantization = "4bit"
        config.training.batch_size = 4
        config.training.max_seq_length = 2048

        resources = backend.estimate_resources(config)
        assert resources["vram_mb"] > 0


# ---------------------------------------------------------------------------
# SentenceTransformersBackend tests
# ---------------------------------------------------------------------------


class TestSentenceTransformersBackend:
    """Tests for the Sentence Transformers backend."""

    def test_name(self) -> None:
        from forgeml.backends.sentence_transformers import SentenceTransformersBackend

        backend = SentenceTransformersBackend()
        assert backend.name == "sentence-transformers"

    def test_supported_tasks(self) -> None:
        from forgeml.backends.sentence_transformers import SentenceTransformersBackend

        backend = SentenceTransformersBackend()
        assert "text/embedding" in backend.supported_tasks
        assert "text/retrieval" in backend.supported_tasks

    def test_check_requirements_returns_bool(self) -> None:
        from forgeml.backends.sentence_transformers import SentenceTransformersBackend

        backend = SentenceTransformersBackend()
        result = backend.check_requirements()
        assert isinstance(result, bool)

    def test_check_requirements_all_present(self) -> None:
        from forgeml.backends.sentence_transformers import SentenceTransformersBackend

        backend = SentenceTransformersBackend()
        with patch("importlib.util.find_spec", return_value=MagicMock()):
            assert backend.check_requirements() is True

    def test_check_requirements_missing(self) -> None:
        from forgeml.backends.sentence_transformers import SentenceTransformersBackend

        backend = SentenceTransformersBackend()
        with patch("importlib.util.find_spec", return_value=None):
            assert backend.check_requirements() is False

    def test_is_base_backend_not_llm_backend(self) -> None:
        from forgeml.backends.base import BaseBackend, LLMBackend
        from forgeml.backends.sentence_transformers import SentenceTransformersBackend

        backend = SentenceTransformersBackend()
        assert isinstance(backend, BaseBackend)
        assert not isinstance(backend, LLMBackend)

    def test_estimate_resources(self) -> None:
        from forgeml.backends.sentence_transformers import SentenceTransformersBackend

        backend = SentenceTransformersBackend()
        config = MagicMock()
        config.training.batch_size = 32

        resources = backend.estimate_resources(config)
        assert resources["vram_mb"] > 0
        assert resources["disk_mb"] > 0
