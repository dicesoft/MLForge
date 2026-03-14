"""Tests for Phase 3 verification gap fixes (G5, G4)."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# G5: Catch GatedRepoError directly
# ---------------------------------------------------------------------------


class TestGatedRepoErrorLoader:
    """G5: loader.py catches GatedRepoError before string matching."""

    def test_gated_repo_error_gives_friendly_message(self):
        """When GatedRepoError is raised, produce a friendly NetworkError."""
        from forgeml.exceptions import NetworkError

        # Create a mock GatedRepoError class
        mock_error = type("GatedRepoError", (Exception,), {})
        exc_instance = mock_error("You need access to this gated repo")

        with (
            patch("forgeml.data.loader.GatedRepoError", mock_error),
            patch("forgeml.data.loader.estimate_dataset_size", return_value=None),
            patch("datasets.load_dataset", side_effect=exc_instance),
        ):
            from forgeml.data.loader import _load_hf_dataset

            config = MagicMock()
            config.split = "train"
            config.streaming = False
            config.trust_remote_code = False
            config.subset = None
            config.columns = None
            config.max_samples = None

            with pytest.raises(NetworkError, match="gated dataset"):
                _load_hf_dataset("some/gated-dataset", config)

    def test_string_fallback_still_works(self):
        """When GatedRepoError is None (old hf_hub), string matching still catches it."""
        from forgeml.exceptions import NetworkError

        exc_instance = Exception("Access to this gated repo is restricted")

        with (
            patch("forgeml.data.loader.GatedRepoError", None),
            patch("forgeml.data.loader.estimate_dataset_size", return_value=None),
            patch("datasets.load_dataset", side_effect=exc_instance),
        ):
            from forgeml.data.loader import _load_hf_dataset

            config = MagicMock()
            config.split = "train"
            config.streaming = False
            config.trust_remote_code = False
            config.subset = None
            config.columns = None
            config.max_samples = None

            with pytest.raises(NetworkError, match="gated dataset"):
                _load_hf_dataset("some/gated-dataset", config)

    def test_non_gated_error_raises_network_error(self):
        """Non-gated exceptions become generic NetworkError."""
        from forgeml.exceptions import NetworkError

        exc_instance = Exception("Connection timeout")

        with (
            patch("forgeml.data.loader.GatedRepoError", None),
            patch("forgeml.data.loader.estimate_dataset_size", return_value=None),
            patch("datasets.load_dataset", side_effect=exc_instance),
        ):
            from forgeml.data.loader import _load_hf_dataset

            config = MagicMock()
            config.split = "train"
            config.streaming = False
            config.trust_remote_code = False
            config.subset = None
            config.columns = None
            config.max_samples = None

            with pytest.raises(NetworkError, match="Failed to load dataset"):
                _load_hf_dataset("some/dataset", config)


class TestGatedRepoErrorVisionLoader:
    """G5: vision_loader.py catches GatedRepoError before string matching."""

    def test_gated_repo_error_gives_friendly_message(self):
        """When GatedRepoError is raised, produce a friendly NetworkError."""
        from forgeml.exceptions import NetworkError

        mock_error = type("GatedRepoError", (Exception,), {})
        exc_instance = mock_error("You need access to this gated repo")

        with (
            patch("forgeml.data.vision_loader.GatedRepoError", mock_error),
            patch("forgeml.data.vision_loader.estimate_dataset_size", return_value=None),
            patch("datasets.load_dataset", side_effect=exc_instance),
        ):
            from forgeml.data.vision_loader import load_hf_vision_dataset_with_size_check

            with pytest.raises(NetworkError, match="gated dataset"):
                load_hf_vision_dataset_with_size_check("some/gated-vision")

    def test_string_fallback_still_works(self):
        """When GatedRepoError is None, string matching still catches gated errors."""
        from forgeml.exceptions import NetworkError

        exc_instance = Exception("Access to this gated repo is restricted")

        with (
            patch("forgeml.data.vision_loader.GatedRepoError", None),
            patch("forgeml.data.vision_loader.estimate_dataset_size", return_value=None),
            patch("datasets.load_dataset", side_effect=exc_instance),
        ):
            from forgeml.data.vision_loader import load_hf_vision_dataset_with_size_check

            with pytest.raises(NetworkError, match="gated dataset"):
                load_hf_vision_dataset_with_size_check("some/gated-vision")


# ---------------------------------------------------------------------------
# G4: Warn when backend_config is unused
# ---------------------------------------------------------------------------


class TestBackendConfigWarning:
    """G4: Warn when backend_config is set but backend doesn't support it."""

    def test_supports_backend_config_default_false(self):
        """BaseBackend.supports_backend_config defaults to False."""
        from forgeml.backends.base import BaseBackend

        assert BaseBackend.supports_backend_config is False

    def test_axolotl_supports_backend_config(self):
        """Axolotl backend declares supports_backend_config = True."""
        from forgeml.backends.axolotl import AxolotlBackend

        assert AxolotlBackend.supports_backend_config is True

    def test_torchtune_supports_backend_config(self):
        """torchtune backend declares supports_backend_config = True."""
        from forgeml.backends.torchtune_backend import TorchtuneBackend

        assert TorchtuneBackend.supports_backend_config is True

    def test_unsupported_backend_with_backend_config_warns(self, caplog):
        """TRL with backend_config triggers a warning."""
        from forgeml.cli._train_utils import resolve_backend

        # Create a mock backend that doesn't support backend_config
        mock_backend = MagicMock()
        mock_backend.name = "trl"
        mock_backend.supports_backend_config = False

        mock_config = MagicMock()
        mock_config.backend = "trl"
        mock_config.task.type = "text/chat"
        mock_config.backend_config = {"some_key": "some_value"}

        with (
            patch("forgeml.backends.registry.get_backend", return_value=mock_backend),
            caplog.at_level(logging.WARNING),
        ):
            backend, name = resolve_backend(mock_config)

        assert "does not use it" in caplog.text
        assert "trl" in caplog.text

    def test_supported_backend_with_backend_config_no_warning(self, caplog):
        """Axolotl with backend_config does NOT trigger a warning."""
        from forgeml.cli._train_utils import resolve_backend

        mock_backend = MagicMock()
        mock_backend.name = "axolotl"
        mock_backend.supports_backend_config = True

        mock_config = MagicMock()
        mock_config.backend = "axolotl"
        mock_config.task.type = "text/chat"
        mock_config.backend_config = {"deepspeed": "ds_config.json"}

        with (
            patch("forgeml.backends.registry.get_backend", return_value=mock_backend),
            caplog.at_level(logging.WARNING),
        ):
            backend, name = resolve_backend(mock_config)

        assert "does not use it" not in caplog.text

    def test_no_backend_config_no_warning(self, caplog):
        """No backend_config at all → no warning."""
        from forgeml.cli._train_utils import resolve_backend

        mock_backend = MagicMock()
        mock_backend.name = "trl"
        mock_backend.supports_backend_config = False

        mock_config = MagicMock()
        mock_config.backend = "trl"
        mock_config.task.type = "text/chat"
        mock_config.backend_config = {}

        with (
            patch("forgeml.backends.registry.get_backend", return_value=mock_backend),
            caplog.at_level(logging.WARNING),
        ):
            backend, name = resolve_backend(mock_config)

        assert "does not use it" not in caplog.text

    def test_auto_backend_with_backend_config_warns(self, caplog):
        """Auto-selected backend that doesn't support backend_config warns."""
        from forgeml.cli._train_utils import resolve_backend

        mock_backend = MagicMock()
        mock_backend.name = "trl"
        mock_backend.supports_backend_config = False

        mock_config = MagicMock()
        mock_config.backend = "auto"
        mock_config.task.type = "text/chat"
        mock_config.backend_config = {"some_key": "val"}

        with (
            patch("forgeml.backends.registry.get_for_task", return_value=mock_backend),
            patch("forgeml.cli._helpers.info"),
            caplog.at_level(logging.WARNING),
        ):
            backend, name = resolve_backend(mock_config)

        assert "does not use it" in caplog.text
