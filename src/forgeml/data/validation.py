"""Data validation — check datasets before training."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from forgeml.data.formats import DataFormat, get_required_columns
from forgeml.exceptions import ConfigError

logger = logging.getLogger(__name__)


@dataclass
class DatasetStats:
    """Statistics about a validated dataset."""

    num_samples: int = 0
    num_columns: int = 0
    column_names: list[str] = field(default_factory=list)
    empty_samples: int = 0
    avg_text_length: float = 0.0
    warnings: list[str] = field(default_factory=list)


def validate_dataset(dataset: Any, fmt: DataFormat | str) -> DatasetStats:
    """Validate a dataset against its expected format.

    Checks that required columns exist, warns about empty/null samples,
    and reports statistics.

    Args:
        dataset: HuggingFace Dataset to validate.
        fmt: Expected data format.

    Returns:
        DatasetStats with validation results and statistics.

    Raises:
        ConfigError: If required columns are missing.
    """
    if isinstance(fmt, str):
        try:
            fmt = DataFormat(fmt)
        except ValueError:
            raise ConfigError(f"Unknown format '{fmt}'")

    stats = DatasetStats(
        num_samples=len(dataset),
        num_columns=len(dataset.column_names),
        column_names=list(dataset.column_names),
    )

    if stats.num_samples == 0:
        stats.warnings.append("Dataset is empty (0 samples).")
        return stats

    # Check required columns
    required = get_required_columns(fmt)
    actual_columns = set(dataset.column_names)
    missing = [col for col in required if col not in actual_columns]

    if missing:
        raise ConfigError(
            f"Dataset is missing required columns for '{fmt.value}' format: "
            f"{', '.join(missing)}. "
            f"Required columns: {', '.join(required)}. "
            f"Found columns: {', '.join(sorted(actual_columns))}."
        )

    # Check for empty/null samples
    empty_count = 0
    text_lengths: list[int] = []

    primary_col = required[0]
    for i in range(min(stats.num_samples, 1000)):  # Sample up to 1000 rows
        value = dataset[i][primary_col]
        if value is None or (isinstance(value, str) and not value.strip()):
            empty_count += 1
        elif isinstance(value, str):
            text_lengths.append(len(value))
        elif isinstance(value, list):
            text_lengths.append(sum(len(str(item)) for item in value))

    stats.empty_samples = empty_count

    if text_lengths:
        stats.avg_text_length = sum(text_lengths) / len(text_lengths)

    if empty_count > 0:
        pct = empty_count / min(stats.num_samples, 1000) * 100
        stats.warnings.append(
            f"Found {empty_count} empty/null samples in '{primary_col}' column "
            f"({pct:.1f}% of sampled rows)."
        )

    if stats.num_samples < 10:
        stats.warnings.append(
            f"Very small dataset ({stats.num_samples} samples). "
            f"Consider using more data for better results."
        )

    for warning in stats.warnings:
        logger.warning(warning)

    return stats
