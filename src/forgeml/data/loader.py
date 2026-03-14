"""Data loading — HuggingFace datasets, local JSONL, local CSV."""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

from forgeml.data.size_utils import (
    DEFAULT_HF_SIZE_THRESHOLD_BYTES,
    estimate_dataset_size,
    format_size,
)
from forgeml.exceptions import BackendError, ConfigError, NetworkError

if TYPE_CHECKING:
    from forgeml.config.models import DatasetConfig

logger = logging.getLogger(__name__)

# Lazy import GatedRepoError — may not exist in older huggingface_hub versions
try:
    from huggingface_hub.errors import GatedRepoError
except ImportError:
    GatedRepoError = None  # type: ignore[assignment,misc]


def load_training_data(
    config: DatasetConfig,
    yes: bool = False,
    confirm_callback: Any | None = None,
) -> Any:
    """Load training data based on the dataset configuration.

    Supports:
    - HuggingFace Hub datasets (by name)
    - Local JSONL files (.jsonl, .json)
    - Local CSV files (.csv)

    Args:
        config: DatasetConfig with path/name and split info.
        yes: If True, skip confirmation prompt for large downloads.
        confirm_callback: Optional callback function(size_str) -> bool for confirmation.
                       If not provided and size exceeds threshold, warns but proceeds.

    Returns:
        A HuggingFace Dataset object, or a dict with "train" and optionally
        "val" and/or "test" keys when val_split/test_split are configured.

    Raises:
        ConfigError: If both path and name are missing, or file not found.
        NetworkError: If HF hub download fails.
        BackendError: If the datasets library is not available.
    """
    import importlib.util

    if importlib.util.find_spec("datasets") is None:
        raise BackendError(
            "The 'datasets' package is required for data loading. "
            "Install with: pip install datasets"
        )

    # Determine source: local file or HF hub
    source = config.path or config.name
    if not source:
        raise ConfigError(
            "Dataset configuration must specify either 'path' (local file) "
            "or 'name' (HuggingFace dataset)."
        )

    local_path = Path(source)

    # Local file loading
    if local_path.exists() and local_path.is_file():
        dataset = _load_local_file(str(local_path), config)
    else:
        # HuggingFace hub loading
        dataset = _load_hf_dataset(source, config, yes=yes, confirm_callback=confirm_callback)

    # Apply val_split and test_split
    return _apply_splits(dataset, config, source)


def _apply_splits(dataset: Any, config: DatasetConfig, source: str) -> Any:
    """Apply val_split and test_split to produce a dict with train/val/test keys.

    If neither val_split nor test_split is configured, returns the dataset as-is
    for backwards compatibility.
    """
    if config.val_split is None and config.test_split is None:
        return dataset

    from datasets import load_dataset

    result: dict[str, Any] = {}

    # Handle val_split
    if config.val_split is not None:
        if isinstance(config.val_split, float):
            splits = dataset.train_test_split(test_size=config.val_split, seed=42)
            dataset = splits["train"]
            result["val"] = splits["test"]
            logger.info(
                "Val split (%.0f%%): %d train, %d validation samples",
                config.val_split * 100,
                len(dataset),
                len(result["val"]),
            )
        elif isinstance(config.val_split, str):
            logger.info("Loading validation split '%s' from HF dataset", config.val_split)
            val_kwargs: dict[str, Any] = {
                "split": config.val_split,
                "trust_remote_code": config.trust_remote_code,
            }
            subset = config.subset or (config.columns.get("subset") if config.columns else None)
            val_dataset = load_dataset(source, subset, **val_kwargs)
            result["val"] = val_dataset

    # Handle test_split
    if config.test_split is not None:
        if isinstance(config.test_split, float):
            splits = dataset.train_test_split(test_size=config.test_split, seed=42)
            dataset = splits["train"]
            result["test"] = splits["test"]
            logger.info(
                "Test split (%.0f%%): %d train, %d test samples",
                config.test_split * 100,
                len(dataset),
                len(result["test"]),
            )
        elif isinstance(config.test_split, str):
            logger.info("Loading test split '%s' from HF dataset", config.test_split)
            test_kwargs: dict[str, Any] = {
                "split": config.test_split,
                "trust_remote_code": config.trust_remote_code,
            }
            subset = config.subset or (config.columns.get("subset") if config.columns else None)
            test_dataset = load_dataset(source, subset, **test_kwargs)
            result["test"] = test_dataset

    result["train"] = dataset
    return result


def _load_local_file(path: str, config: DatasetConfig) -> Any:
    """Load a local JSONL or CSV file as a dataset."""
    from datasets import load_dataset

    path_obj = Path(path)
    suffix = path_obj.suffix.lower()

    if suffix in (".jsonl", ".json"):
        file_type = "json"
    elif suffix == ".csv":
        file_type = "csv"
    else:
        raise ConfigError(
            f"Unsupported file format: '{suffix}'. Supported formats: .jsonl, .json, .csv"
        )

    logger.info("Loading local dataset from %s", path)

    try:
        ds = load_dataset(file_type, data_files=path, split=config.split)
    except Exception as exc:
        raise ConfigError(f"Failed to load local file '{path}': {exc}") from exc

    return _maybe_limit_samples(ds, config)


def _load_hf_dataset(
    name: str,
    config: DatasetConfig,
    yes: bool = False,
    confirm_callback: Any | None = None,
) -> Any:
    """Load a dataset from HuggingFace Hub with size checking."""
    from datasets import load_dataset

    # Check for HF token for gated models
    hf_token = os.environ.get("HF_TOKEN")

    # Check dataset size before downloading
    subset = config.subset or (config.columns.get("subset") if config.columns else None)
    dataset_size = estimate_dataset_size(name, subset)

    if dataset_size and dataset_size > DEFAULT_HF_SIZE_THRESHOLD_BYTES and not yes:
        size_str = format_size(dataset_size)
        logger.warning(
            "Dataset '%s' is approximately %s. "
            "Large downloads may take significant time and bandwidth.",
            name,
            size_str,
        )

        if confirm_callback:
            proceed = confirm_callback(size_str)
            if not proceed:
                raise ConfigError(f"Download cancelled by user for dataset: {name}")

    logger.info("Loading dataset '%s' from HuggingFace Hub", name)

    try:
        kwargs: dict[str, Any] = {
            "split": config.split,
            "streaming": config.streaming,
            "trust_remote_code": config.trust_remote_code,
        }
        if hf_token:
            kwargs["token"] = hf_token

        ds = load_dataset(name, subset, **kwargs)
    except Exception as exc:
        # Check for GatedRepoError directly (preferred), fall back to string matching
        is_gated = GatedRepoError is not None and isinstance(exc, GatedRepoError)
        if not is_gated:
            error_msg = str(exc)
            is_gated = "gated" in error_msg.lower() or "401" in error_msg or "403" in error_msg
        if is_gated:
            raise NetworkError(
                f"Access denied for dataset '{name}'. This may be a gated dataset.\n"
                "Set the HF_TOKEN environment variable with a valid HuggingFace token:\n"
                "  export HF_TOKEN=hf_..."
            ) from exc
        raise NetworkError(f"Failed to load dataset '{name}': {exc}") from exc

    return _maybe_limit_samples(ds, config)


def _maybe_limit_samples(dataset: Any, config: DatasetConfig) -> Any:
    """Optionally limit the number of samples in the dataset.

    For streaming datasets, uses take().
    For regular datasets, uses select() with random indices.

    Args:
        dataset: The loaded dataset.
        config: DatasetConfig with max_samples and streaming settings.

    Returns:
        The dataset, possibly limited to max_samples.
    """
    if not config.max_samples:
        return dataset

    if config.streaming:
        # For streaming datasets, use take()
        logger.info("Limiting streaming dataset to %d samples", config.max_samples)
        return dataset.take(config.max_samples)
    else:
        # For regular datasets, use select() if larger than max_samples
        dataset_len = len(dataset) if hasattr(dataset, "__len__") else None
        if dataset_len and dataset_len > config.max_samples:
            logger.info("Limiting dataset from %d to %d samples", dataset_len, config.max_samples)
            # Select random indices for better representation
            indices = random.sample(range(dataset_len), config.max_samples)
            return dataset.select(indices)
        return dataset
