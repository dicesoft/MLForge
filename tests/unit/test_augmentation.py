"""Unit tests for Phase 3a data augmentation module."""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from forgeml.config.models import AugmentationConfig

# ---------------------------------------------------------------------------
# AugmentationConfig validation tests
# ---------------------------------------------------------------------------


class TestAugmentationConfigValidation:
    """Tests for AugmentationConfig Pydantic model."""

    def test_default_values(self) -> None:
        cfg = AugmentationConfig()
        assert cfg.enabled is False
        assert cfg.methods == []
        assert cfg.strength == 0.5
        assert cfg.probability == 0.5

    def test_custom_values(self) -> None:
        cfg = AugmentationConfig(
            enabled=True,
            methods=["horizontal_flip", "rotate"],
            strength=0.8,
            probability=0.7,
        )
        assert cfg.enabled is True
        assert len(cfg.methods) == 2
        assert cfg.strength == 0.8
        assert cfg.probability == 0.7

    def test_invalid_strength_too_high(self) -> None:
        with pytest.raises(ValueError, match="strength must be between"):
            AugmentationConfig(strength=1.5)

    def test_invalid_strength_negative(self) -> None:
        with pytest.raises(ValueError, match="strength must be between"):
            AugmentationConfig(strength=-0.1)

    def test_invalid_probability_too_high(self) -> None:
        with pytest.raises(ValueError, match="probability must be between"):
            AugmentationConfig(probability=1.5)

    def test_invalid_probability_negative(self) -> None:
        with pytest.raises(ValueError, match="probability must be between"):
            AugmentationConfig(probability=-0.1)

    def test_boundary_values(self) -> None:
        cfg = AugmentationConfig(strength=0.0, probability=0.0)
        assert cfg.strength == 0.0
        assert cfg.probability == 0.0

        cfg2 = AugmentationConfig(strength=1.0, probability=1.0)
        assert cfg2.strength == 1.0
        assert cfg2.probability == 1.0


# ---------------------------------------------------------------------------
# Vision augmentation tests (mocked albumentations)
# ---------------------------------------------------------------------------


class TestVisionAugmentation:
    """Tests for apply_vision_augmentation with mocked albumentations."""

    def test_vision_augmentation_applies(self) -> None:
        """Verify that vision augmentation processes an image."""
        mock_alb = MagicMock()
        mock_compose = MagicMock()
        mock_compose.return_value = {"image": np.zeros((224, 224, 3), dtype=np.uint8)}
        mock_alb.Compose.return_value = mock_compose
        mock_alb.HorizontalFlip.return_value = MagicMock()

        with patch.dict(sys.modules, {"albumentations": mock_alb}):
            from forgeml.data.augmentation import apply_vision_augmentation

            image = np.zeros((224, 224, 3), dtype=np.uint8)
            config = {
                "methods": ["horizontal_flip"],
                "strength": 0.5,
                "probability": 0.5,
            }
            result = apply_vision_augmentation(image, config)
            assert result is not None

    def test_empty_methods_returns_original(self) -> None:
        """No methods means image is returned unchanged (no optional dep needed)."""
        from forgeml.data.augmentation import apply_vision_augmentation

        image = np.zeros((224, 224, 3), dtype=np.uint8)
        config = {"methods": [], "strength": 0.5, "probability": 0.5}
        result = apply_vision_augmentation(image, config)
        np.testing.assert_array_equal(result, image)


# ---------------------------------------------------------------------------
# Audio augmentation tests (mocked audiomentations)
# ---------------------------------------------------------------------------


class TestAudioAugmentation:
    """Tests for apply_audio_augmentation with mocked audiomentations."""

    def test_empty_methods_returns_original(self) -> None:
        """No methods means waveform is returned unchanged (no optional dep needed)."""
        from forgeml.data.augmentation import apply_audio_augmentation

        waveform = np.zeros(16000, dtype=np.float32)
        config = {"methods": [], "strength": 0.5, "probability": 0.5}
        result = apply_audio_augmentation(waveform, 16000, config)
        np.testing.assert_array_equal(result, waveform)
