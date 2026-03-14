"""Cross-modality data augmentation.

Supports vision augmentation via Albumentations and audio augmentation
via audiomentations. All heavy dependencies are lazy-imported.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from forgeml.exceptions import DataPipelineError

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)


def apply_vision_augmentation(
    image: Any,
    config: dict[str, Any],
) -> Any:
    """Apply vision augmentation to an image.

    Args:
        image: Input image as numpy array (HWC format, uint8).
        config: Augmentation config dict with keys:
            - methods: list of augmentation method names
            - strength: augmentation strength (0.0-1.0)
            - probability: per-transform probability (0.0-1.0)

    Returns:
        Augmented image as numpy array.

    Raises:
        DataPipelineError: If albumentations is not installed or augmentation fails.
    """
    methods = config.get("methods", [])
    if not methods:
        return image

    try:
        import albumentations as alb  # noqa: N812
    except ImportError as exc:
        raise DataPipelineError(
            f"Missing required package: {exc}. Install with: pip install 'forgeml[augmentation]'"
        ) from exc

    strength = config.get("strength", 0.5)
    probability = config.get("probability", 0.5)

    transforms: list[Any] = []
    for method in methods:
        transform = _get_vision_transform(alb, method, strength, probability)
        if transform is not None:
            transforms.append(transform)

    if not transforms:
        return image

    try:
        pipeline = alb.Compose(transforms)
        result = pipeline(image=image)
        return result["image"]
    except Exception as exc:
        raise DataPipelineError(f"Vision augmentation failed: {exc}") from exc


def apply_audio_augmentation(
    waveform: np.ndarray,
    sample_rate: int,
    config: dict[str, Any],
) -> np.ndarray:
    """Apply audio augmentation to a waveform.

    Args:
        waveform: Input audio waveform as 1D numpy array.
        sample_rate: Audio sample rate in Hz.
        config: Augmentation config dict with keys:
            - methods: list of augmentation method names
            - strength: augmentation strength (0.0-1.0)
            - probability: per-transform probability (0.0-1.0)

    Returns:
        Augmented waveform as numpy array.

    Raises:
        DataPipelineError: If audiomentations is not installed or augmentation fails.
    """
    methods = config.get("methods", [])
    if not methods:
        return waveform

    try:
        import audiomentations as audm  # noqa: N812
    except ImportError as exc:
        raise DataPipelineError(
            f"Missing required package: {exc}. Install with: pip install 'forgeml[augmentation]'"
        ) from exc

    strength = config.get("strength", 0.5)
    probability = config.get("probability", 0.5)

    transforms: list[Any] = []
    for method in methods:
        transform = _get_audio_transform(audm, method, strength, probability)
        if transform is not None:
            transforms.append(transform)

    if not transforms:
        return waveform

    try:
        pipeline = audm.Compose(transforms)
        result = pipeline(samples=waveform, sample_rate=sample_rate)
        return result
    except Exception as exc:
        raise DataPipelineError(f"Audio augmentation failed: {exc}") from exc


def _get_vision_transform(
    alb: Any,
    method: str,
    strength: float,
    probability: float,
) -> Any:
    """Get an albumentations transform by name.

    Args:
        alb: The albumentations module.
        method: Transform name (e.g., "horizontal_flip", "rotate").
        strength: Augmentation strength factor.
        probability: Per-transform probability.

    Returns:
        An albumentations transform, or None if unknown.
    """
    method_lower = method.lower().replace("-", "_")
    transform_map: dict[str, Any] = {
        "horizontal_flip": lambda: alb.HorizontalFlip(p=probability),
        "vertical_flip": lambda: alb.VerticalFlip(p=probability),
        "rotate": lambda: alb.Rotate(limit=int(30 * strength), p=probability),
        "brightness_contrast": lambda: alb.RandomBrightnessContrast(
            brightness_limit=0.2 * strength,
            contrast_limit=0.2 * strength,
            p=probability,
        ),
        "blur": lambda: alb.GaussianBlur(
            blur_limit=(3, max(3, int(7 * strength))),
            p=probability,
        ),
        "noise": lambda: alb.GaussNoise(
            var_limit=(10.0 * strength, 50.0 * strength),
            p=probability,
        ),
        "crop": lambda: alb.RandomCrop(
            height=int(224 * (1 - 0.2 * strength)),
            width=int(224 * (1 - 0.2 * strength)),
            p=probability,
        ),
        "color_jitter": lambda: alb.ColorJitter(
            brightness=0.2 * strength,
            contrast=0.2 * strength,
            saturation=0.2 * strength,
            hue=0.1 * strength,
            p=probability,
        ),
    }

    factory = transform_map.get(method_lower)
    if factory is None:
        logger.warning("Unknown vision augmentation method: %s", method)
        return None
    return factory()


def _get_audio_transform(
    audm: Any,
    method: str,
    strength: float,
    probability: float,
) -> Any:
    """Get an audiomentations transform by name.

    Args:
        audm: The audiomentations module.
        method: Transform name (e.g., "add_noise", "time_stretch").
        strength: Augmentation strength factor.
        probability: Per-transform probability.

    Returns:
        An audiomentations transform, or None if unknown.
    """
    method_lower = method.lower().replace("-", "_")
    transform_map: dict[str, Any] = {
        "add_noise": lambda: audm.AddGaussianNoise(
            min_amplitude=0.001 * strength,
            max_amplitude=0.015 * strength,
            p=probability,
        ),
        "time_stretch": lambda: audm.TimeStretch(
            min_rate=max(0.8, 1.0 - 0.2 * strength),
            max_rate=min(1.2, 1.0 + 0.2 * strength),
            p=probability,
        ),
        "pitch_shift": lambda: audm.PitchShift(
            min_semitones=-int(4 * strength),
            max_semitones=int(4 * strength),
            p=probability,
        ),
        "shift": lambda: audm.Shift(
            min_shift=-0.5 * strength,
            max_shift=0.5 * strength,
            p=probability,
        ),
        "gain": lambda: audm.Gain(
            min_gain_db=-12.0 * strength,
            max_gain_db=12.0 * strength,
            p=probability,
        ),
    }

    factory = transform_map.get(method_lower)
    if factory is None:
        logger.warning("Unknown audio augmentation method: %s", method)
        return None
    return factory()


# ---------------------------------------------------------------------------
# Text augmentation via nlpaug
# ---------------------------------------------------------------------------


def apply_text_augmentation(
    text: str,
    config: dict[str, Any],
) -> str:
    """Apply text augmentation using nlpaug.

    Args:
        text: Input text string.
        config: Augmentation config dict with keys:
            - methods: list of augmentation method names
            - strength: augmentation strength (0.0-1.0), controls aug_p
            - probability: probability of applying each augmentation (0.0-1.0)

    Returns:
        Augmented text string.

    Raises:
        DataPipelineError: If nlpaug is not installed or augmentation fails.
    """
    methods = config.get("methods", [])
    strength = config.get("strength", 0.5)

    if not methods:
        return text

    try:
        import nlpaug.augmenter.word as naw  # noqa: N812
    except ImportError as exc:
        raise DataPipelineError(
            f"Missing required package: {exc}. Install with: pip install 'forgeml[nlpaug]'"
        ) from exc

    import random

    probability = config.get("probability", 0.5)
    result = text

    for method in methods:
        if random.random() > probability:
            continue
        augmenter = _get_text_augmenter(naw, method, strength)
        if augmenter is not None:
            try:
                augmented = augmenter.augment(result)
                if isinstance(augmented, list):
                    augmented = augmented[0] if augmented else result
                if augmented:
                    result = augmented
            except Exception:
                logger.warning("Text augmentation method '%s' failed, skipping.", method)

    return result


def _get_text_augmenter(
    naw: Any,
    method: str,
    strength: float,
) -> Any:
    """Get an nlpaug word augmenter by name.

    Args:
        naw: The ``nlpaug.augmenter.word`` module.
        method: Augmentation method name.
        strength: Augmentation strength factor (controls ``aug_p``).

    Returns:
        An nlpaug augmenter instance, or None if unknown.
    """
    method_lower = method.lower().replace("-", "_")
    aug_p = max(0.05, min(0.5, strength * 0.5))

    augmenter_map: dict[str, Any] = {
        "synonym_replacement": lambda: naw.SynonymAug(
            aug_src="wordnet",
            aug_p=aug_p,
        ),
        "random_insertion": lambda: naw.ContextualWordEmbsAug(
            action="insert",
            aug_p=aug_p,
        ),
        "random_swap": lambda: naw.RandomWordAug(
            action="swap",
            aug_p=aug_p,
        ),
        "random_deletion": lambda: naw.RandomWordAug(
            action="delete",
            aug_p=aug_p,
        ),
    }

    factory = augmenter_map.get(method_lower)
    if factory is None:
        logger.warning("Unknown text augmentation method: %s", method)
        return None
    try:
        return factory()
    except Exception:
        logger.warning("Failed to create text augmenter '%s'.", method)
        return None
