"""Shared dataset size estimation and formatting utilities.

Provides a robust size estimator that falls back to HfApi file metadata
when builder.info is unavailable (e.g. partitioned parquet datasets).
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# Default size threshold for prompting user approval (1 GB)
DEFAULT_HF_SIZE_THRESHOLD_BYTES = 1_000_000_000


def estimate_dataset_size(dataset_name: str, subset: str | None = None) -> int | None:
    """Estimate dataset size with HfApi fallback for partitioned datasets.

    Tries two approaches:
    1. ``load_dataset_builder`` metadata (fast, but returns 0 for partitioned parquet).
    2. ``HfApi.dataset_info`` with ``files_metadata=True`` — sums repo file sizes.

    Args:
        dataset_name: Name of the dataset on HF Hub (e.g., 'org/dataset').
        subset: Optional subset/config name.

    Returns:
        Size in bytes, or ``None`` if it cannot be determined.
    """
    # Try 1: builder.info (existing approach — works for most datasets)
    try:
        from datasets import load_dataset_builder

        builder = load_dataset_builder(dataset_name, subset)
        if builder.info.size_in_bytes:
            return int(builder.info.size_in_bytes)

        # Try to estimate from split sizes
        total = sum(
            si.num_bytes
            for _, si in (builder.info.splits or {}).items()
            if hasattr(si, "num_bytes") and si.num_bytes
        )
        if total > 0:
            return total
    except Exception:
        pass

    # Try 2: HfApi — sum file sizes from repo metadata (works for partitioned parquet)
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        info = api.dataset_info(dataset_name, files_metadata=True)
        total = sum(s.size for s in info.siblings if s.size is not None)
        return total if total > 0 else None
    except Exception:
        return None


def format_size(size_bytes: int) -> str:
    """Format bytes as a human-readable string."""
    if size_bytes >= 1_000_000_000:
        return f"{size_bytes / 1_000_000_000:.1f} GB"
    if size_bytes >= 1_000_000:
        return f"{size_bytes / 1_000_000:.0f} MB"
    if size_bytes >= 1_000:
        return f"{size_bytes / 1_000:.0f} KB"
    return f"{size_bytes} bytes"
