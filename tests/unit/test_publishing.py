"""Unit tests for the publishing module (Task #42)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


def _mock_huggingface_hub(
    whoami_return=None,
    whoami_side_effect=None,
    upload_side_effect=None,
    get_token_return=None,
):
    """Create a mock huggingface_hub module with configurable behavior."""
    mock_hf = MagicMock()
    mock_api_instance = MagicMock()

    if whoami_return is not None:
        mock_api_instance.whoami.return_value = whoami_return
    if whoami_side_effect is not None:
        mock_api_instance.whoami.side_effect = whoami_side_effect
    if upload_side_effect is not None:
        mock_api_instance.upload_folder.side_effect = upload_side_effect

    mock_hf.HfApi.return_value = mock_api_instance
    mock_hf.HfFolder.get_token.return_value = get_token_return
    return mock_hf, mock_api_instance


# ---------------------------------------------------------------------------
# Token validation tests
# ---------------------------------------------------------------------------


class TestGetHFToken:
    """Tests for HuggingFace token retrieval."""

    def test_token_from_env_var(self) -> None:
        from forgeml.publishing.hub import _get_hf_token

        with patch.dict(os.environ, {"HF_TOKEN": "test-token-123"}):
            token = _get_hf_token()
            assert token == "test-token-123"

    def test_token_from_hf_folder(self) -> None:
        from forgeml.publishing.hub import _get_hf_token

        mock_hf, _ = _mock_huggingface_hub(get_token_return="cached-token-456")
        env_without_hf = {k: v for k, v in os.environ.items() if k != "HF_TOKEN"}

        with (
            patch.dict(os.environ, env_without_hf, clear=True),
            patch.dict(sys.modules, {"huggingface_hub": mock_hf}),
        ):
            token = _get_hf_token()
            assert token == "cached-token-456"

    def test_no_token_raises(self) -> None:
        from forgeml.exceptions import PublishingError
        from forgeml.publishing.hub import _get_hf_token

        mock_hf, _ = _mock_huggingface_hub(get_token_return=None)
        env_without_hf = {k: v for k, v in os.environ.items() if k != "HF_TOKEN"}

        with (
            patch.dict(os.environ, env_without_hf, clear=True),
            patch.dict(sys.modules, {"huggingface_hub": mock_hf}),
        ):
            with pytest.raises(PublishingError, match="No HuggingFace token"):
                _get_hf_token()


class TestValidateToken:
    """Tests for HuggingFace token validation."""

    def test_valid_token(self) -> None:
        from forgeml.publishing.hub import _validate_token

        mock_hf, _ = _mock_huggingface_hub(
            whoami_return={
                "name": "testuser",
                "auth": {"accessToken": {"role": "write"}},
            }
        )

        with patch.dict(sys.modules, {"huggingface_hub": mock_hf}):
            username = _validate_token("valid-token")
            assert username == "testuser"

    def test_invalid_token_raises(self) -> None:
        from forgeml.exceptions import PublishingError
        from forgeml.publishing.hub import _validate_token

        mock_hf, _ = _mock_huggingface_hub(whoami_side_effect=Exception("401 Unauthorized"))

        with patch.dict(sys.modules, {"huggingface_hub": mock_hf}):
            with pytest.raises(PublishingError, match="Invalid or expired"):
                _validate_token("bad-token")

    def test_read_only_token_raises(self) -> None:
        from forgeml.exceptions import PublishingError
        from forgeml.publishing.hub import _validate_token

        mock_hf, _ = _mock_huggingface_hub(
            whoami_return={
                "name": "testuser",
                "auth": {"accessToken": {"role": "read"}},
            }
        )

        with patch.dict(sys.modules, {"huggingface_hub": mock_hf}):
            with pytest.raises(PublishingError, match="read-only"):
                _validate_token("read-token")

    def test_no_username_raises(self) -> None:
        from forgeml.exceptions import PublishingError
        from forgeml.publishing.hub import _validate_token

        mock_hf, _ = _mock_huggingface_hub(whoami_return={"name": None, "auth": {}})

        with patch.dict(sys.modules, {"huggingface_hub": mock_hf}):
            with pytest.raises(PublishingError, match="Could not determine username"):
                _validate_token("no-name-token")


# ---------------------------------------------------------------------------
# publish_to_hub tests
# ---------------------------------------------------------------------------


class TestPublishToHub:
    """Tests for the publish_to_hub function."""

    def test_non_directory_raises(self, tmp_path: Path) -> None:
        from forgeml.exceptions import PublishingError
        from forgeml.publishing.hub import publish_to_hub

        file_path = tmp_path / "not-a-dir.txt"
        file_path.write_text("hello")

        mock_hf, _ = _mock_huggingface_hub()
        with patch.dict(sys.modules, {"huggingface_hub": mock_hf}):
            with pytest.raises(PublishingError, match="not a directory"):
                publish_to_hub(file_path, token="test-token")

    def test_nonexistent_path_raises(self) -> None:
        from forgeml.exceptions import PublishingError
        from forgeml.publishing.hub import publish_to_hub

        mock_hf, _ = _mock_huggingface_hub()
        with patch.dict(sys.modules, {"huggingface_hub": mock_hf}):
            with pytest.raises(PublishingError, match="not a directory"):
                publish_to_hub("/nonexistent/path", token="test-token")

    def test_successful_publish(self, tmp_path: Path) -> None:
        from forgeml.publishing.hub import publish_to_hub

        model_dir = tmp_path / "model-output"
        model_dir.mkdir()
        (model_dir / "model.safetensors").write_text("fake-model")

        mock_hf, mock_api_instance = _mock_huggingface_hub(
            whoami_return={
                "name": "testuser",
                "auth": {"accessToken": {"role": "write"}},
            }
        )

        with patch.dict(sys.modules, {"huggingface_hub": mock_hf}):
            url = publish_to_hub(
                model_dir,
                repo_id="testuser/my-model",
                token="test-token",
            )
            assert url == "https://huggingface.co/testuser/my-model"
            mock_api_instance.create_repo.assert_called_once()
            mock_api_instance.upload_folder.assert_called_once()

    def test_upload_failure_raises(self, tmp_path: Path) -> None:
        from forgeml.exceptions import PublishingError
        from forgeml.publishing.hub import publish_to_hub

        model_dir = tmp_path / "model-output"
        model_dir.mkdir()
        (model_dir / "model.safetensors").write_text("fake-model")

        mock_hf, _ = _mock_huggingface_hub(
            whoami_return={
                "name": "testuser",
                "auth": {"accessToken": {"role": "write"}},
            },
            upload_side_effect=Exception("Network error"),
        )

        with patch.dict(sys.modules, {"huggingface_hub": mock_hf}):
            with pytest.raises(PublishingError, match="Failed to upload"):
                publish_to_hub(
                    model_dir,
                    repo_id="testuser/my-model",
                    token="test-token",
                )


# ---------------------------------------------------------------------------
# Folder stats tests
# ---------------------------------------------------------------------------


class TestGetFolderStats:
    """Tests for the folder statistics function."""

    def test_empty_directory(self, tmp_path: Path) -> None:
        from forgeml.publishing.hub import get_folder_stats

        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        file_count, total_mb = get_folder_stats(empty_dir)
        assert file_count == 0
        assert total_mb == 0.0

    def test_directory_with_files(self, tmp_path: Path) -> None:
        from forgeml.publishing.hub import get_folder_stats

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "file1.bin").write_bytes(b"x" * 1024)
        (model_dir / "file2.bin").write_bytes(b"x" * 2048)

        file_count, total_mb = get_folder_stats(model_dir)
        assert file_count == 2
        assert total_mb > 0


# ---------------------------------------------------------------------------
# Model card generation tests
# ---------------------------------------------------------------------------


class TestModelCardGeneration:
    """Tests for model card generation."""

    def test_generate_model_card_basic(self) -> None:
        from forgeml.publishing.model_card import generate_model_card

        config = MagicMock()
        config.model.name = "my-base-model"
        config.task.type = "text/chat"
        config.backend = "trl"
        config.training.epochs = 3
        config.training.batch_size = 4
        config.training.learning_rate = 2e-4
        config.training.max_seq_length = 2048
        config.lora.rank = 16
        config.model.quantization = None
        config.dataset.path = "my-dataset.jsonl"
        config.dataset.name = None
        config.dataset.format = "chatml"
        config.dataset.split = "train"

        card = generate_model_card(config, repo_id="user/my-model")
        assert "my-base-model" in card
        assert "text/chat" in card
        assert "ForgeML" in card
        assert "user/my-model" in card

    def test_generate_model_card_with_metrics(self) -> None:
        from forgeml.publishing.model_card import generate_model_card

        config = MagicMock()
        config.model.name = "model"
        config.task.type = "text/chat"
        config.backend = "auto"
        config.training.epochs = 3
        config.training.batch_size = 4
        config.training.learning_rate = 2e-4
        config.training.max_seq_length = 2048
        config.lora.rank = 16
        config.model.quantization = None
        config.dataset.path = None
        config.dataset.name = "dataset"
        config.dataset.format = "chatml"
        config.dataset.split = "train"

        card = generate_model_card(
            config,
            metrics={"train_loss": 0.5432},
        )
        assert "Training Metrics" in card
        assert "0.5432" in card

    def test_generate_model_card_with_hardware(self) -> None:
        from forgeml.publishing.model_card import generate_model_card

        config = MagicMock()
        config.model.name = "model"
        config.task.type = "text/chat"
        config.backend = "auto"
        config.training.epochs = 3
        config.training.batch_size = 4
        config.training.learning_rate = 2e-4
        config.training.max_seq_length = 2048
        config.lora.rank = 16
        config.model.quantization = None
        config.dataset.path = None
        config.dataset.name = None
        config.dataset.format = None
        config.dataset.split = "train"

        card = generate_model_card(
            config,
            hardware_info={"gpu": "NVIDIA RTX 4090", "vram_mb": 24576},
        )
        assert "Hardware" in card
        assert "RTX 4090" in card

    def test_write_model_card(self, tmp_path: Path) -> None:
        from forgeml.publishing.model_card import write_model_card

        config = MagicMock()
        config.model.name = "model"
        config.task.type = "text/chat"
        config.backend = "auto"
        config.training.epochs = 3
        config.training.batch_size = 4
        config.training.learning_rate = 2e-4
        config.training.max_seq_length = 2048
        config.lora.rank = 16
        config.model.quantization = None
        config.dataset.path = None
        config.dataset.name = None
        config.dataset.format = None
        config.dataset.split = "train"

        readme_path = write_model_card(tmp_path, config, repo_id="user/model")
        assert readme_path.exists()
        assert readme_path.name == "README.md"
        content = readme_path.read_text(encoding="utf-8")
        assert "ForgeML" in content
