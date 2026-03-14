"""Unit tests for dataset size estimation utilities."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from forgeml.data.size_utils import (
    DEFAULT_HF_SIZE_THRESHOLD_BYTES,
    estimate_dataset_size,
    format_size,
)


# ---------------------------------------------------------------------------
# format_size
# ---------------------------------------------------------------------------


class TestFormatSize:
    def test_bytes(self) -> None:
        assert format_size(500) == "500 bytes"

    def test_kilobytes(self) -> None:
        assert format_size(2_500) == "2 KB"

    def test_megabytes(self) -> None:
        assert format_size(50_000_000) == "50 MB"

    def test_gigabytes(self) -> None:
        assert format_size(2_500_000_000) == "2.5 GB"

    def test_zero(self) -> None:
        assert format_size(0) == "0 bytes"

    def test_exact_gb_boundary(self) -> None:
        assert format_size(1_000_000_000) == "1.0 GB"

    def test_exact_mb_boundary(self) -> None:
        assert format_size(1_000_000) == "1 MB"

    def test_exact_kb_boundary(self) -> None:
        assert format_size(1_000) == "1 KB"


# ---------------------------------------------------------------------------
# DEFAULT_HF_SIZE_THRESHOLD_BYTES
# ---------------------------------------------------------------------------


class TestThreshold:
    def test_threshold_is_1gb(self) -> None:
        assert DEFAULT_HF_SIZE_THRESHOLD_BYTES == 1_000_000_000


# ---------------------------------------------------------------------------
# estimate_dataset_size — builder.info path
# ---------------------------------------------------------------------------


class TestEstimateBuilderInfo:
    def test_returns_size_from_builder_info(self) -> None:
        mock_builder = MagicMock()
        mock_builder.info.size_in_bytes = 5_000_000_000

        with patch(
            "forgeml.data.size_utils.estimate_dataset_size.__module__",
            new="forgeml.data.size_utils",
        ):
            pass

        with patch.dict("sys.modules", {"datasets": MagicMock()}):
            with patch(
                "forgeml.data.size_utils.estimate_dataset_size",
                wraps=estimate_dataset_size,
            ):
                # Directly mock the import inside the function
                mock_datasets = MagicMock()
                mock_datasets.load_dataset_builder.return_value = mock_builder
                with patch.dict("sys.modules", {"datasets": mock_datasets}):
                    result = estimate_dataset_size("org/dataset")
                    assert result == 5_000_000_000

    def test_falls_back_to_split_sizes(self) -> None:
        mock_builder = MagicMock()
        mock_builder.info.size_in_bytes = 0  # No top-level size
        split_info = MagicMock()
        split_info.num_bytes = 2_000_000_000
        mock_builder.info.splits = {"train": split_info}

        mock_datasets = MagicMock()
        mock_datasets.load_dataset_builder.return_value = mock_builder
        with patch.dict("sys.modules", {"datasets": mock_datasets}):
            result = estimate_dataset_size("org/dataset")
            assert result == 2_000_000_000


# ---------------------------------------------------------------------------
# estimate_dataset_size — HfApi fallback
# ---------------------------------------------------------------------------


class TestEstimateHfApiFallback:
    def test_falls_back_to_hfapi(self) -> None:
        """When builder returns 0, should try HfApi."""
        mock_datasets = MagicMock()
        mock_builder = MagicMock()
        mock_builder.info.size_in_bytes = 0
        mock_builder.info.splits = {}
        mock_datasets.load_dataset_builder.return_value = mock_builder

        mock_hf_hub = MagicMock()
        sibling1 = MagicMock()
        sibling1.size = 1_000_000_000
        sibling2 = MagicMock()
        sibling2.size = 500_000_000
        mock_hf_hub.HfApi.return_value.dataset_info.return_value.siblings = [
            sibling1,
            sibling2,
        ]

        with patch.dict(
            "sys.modules",
            {"datasets": mock_datasets, "huggingface_hub": mock_hf_hub},
        ):
            result = estimate_dataset_size("org/partitioned-dataset")
            assert result == 1_500_000_000

    def test_returns_none_when_both_fail(self) -> None:
        """When both builder and HfApi fail, return None."""
        mock_datasets = MagicMock()
        mock_datasets.load_dataset_builder.side_effect = Exception("fail")

        mock_hf_hub = MagicMock()
        mock_hf_hub.HfApi.return_value.dataset_info.side_effect = Exception("fail")

        with patch.dict(
            "sys.modules",
            {"datasets": mock_datasets, "huggingface_hub": mock_hf_hub},
        ):
            result = estimate_dataset_size("org/nonexistent")
            assert result is None

    def test_hfapi_returns_none_for_zero_total(self) -> None:
        """When HfApi siblings all have None sizes, return None."""
        mock_datasets = MagicMock()
        mock_builder = MagicMock()
        mock_builder.info.size_in_bytes = 0
        mock_builder.info.splits = {}
        mock_datasets.load_dataset_builder.return_value = mock_builder

        mock_hf_hub = MagicMock()
        sibling = MagicMock()
        sibling.size = None
        mock_hf_hub.HfApi.return_value.dataset_info.return_value.siblings = [sibling]

        with patch.dict(
            "sys.modules",
            {"datasets": mock_datasets, "huggingface_hub": mock_hf_hub},
        ):
            result = estimate_dataset_size("org/empty")
            assert result is None

    def test_subset_passed_to_builder(self) -> None:
        mock_datasets = MagicMock()
        mock_builder = MagicMock()
        mock_builder.info.size_in_bytes = 1_000_000
        mock_datasets.load_dataset_builder.return_value = mock_builder

        with patch.dict("sys.modules", {"datasets": mock_datasets}):
            estimate_dataset_size("org/dataset", subset="train")
            mock_datasets.load_dataset_builder.assert_called_once_with(
                "org/dataset", "train"
            )
