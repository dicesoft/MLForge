"""Unit tests for vision data pipeline (Task #59)."""

from __future__ import annotations

import importlib.machinery
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture(autouse=True)
def _mock_nibabel(monkeypatch):
    """Scope nibabel mock to this module only — prevents leaking to other tests.

    Uses MagicMock (auto-creates nested attrs like nifti1.Nifti1Image) with a
    proper __spec__ so importlib.util.find_spec("nibabel") works cleanly.
    """
    mock = MagicMock()
    mock.__spec__ = importlib.machinery.ModuleSpec("nibabel", None)
    monkeypatch.setitem(sys.modules, "nibabel", mock)


from forgeml.data.size_utils import estimate_dataset_size, format_size
from forgeml.data.vision_loader import (
    ImageStats,
    VisionDataFormat,
    VisionLoader,
    VisionValidator,
    _split_vision_data,
    _stratified_select,
    _stratified_take,
    check_hf_dataset_size,
    extract_hf_vision_to_disk,
    get_hf_dataset_info,
    load_hf_vision_dataset,
)
from forgeml.exceptions import BackendError, ConfigError, NetworkError

# ---------------------------------------------------------------------------
# VisionDataFormat enum tests
# ---------------------------------------------------------------------------


class TestVisionDataFormat:
    """Test VisionDataFormat enum values and membership."""

    def test_image_folder_value(self) -> None:
        assert VisionDataFormat.IMAGE_FOLDER.value == "image_folder"

    def test_coco_value(self) -> None:
        assert VisionDataFormat.COCO.value == "coco"

    def test_yolo_value(self) -> None:
        assert VisionDataFormat.YOLO.value == "yolo"

    def test_enum_count(self) -> None:
        assert len(VisionDataFormat) == 3

    def test_from_string(self) -> None:
        assert VisionDataFormat("image_folder") == VisionDataFormat.IMAGE_FOLDER
        assert VisionDataFormat("coco") == VisionDataFormat.COCO
        assert VisionDataFormat("yolo") == VisionDataFormat.YOLO

    def test_invalid_format_raises(self) -> None:
        with pytest.raises(ValueError):
            VisionDataFormat("invalid_format")


# ---------------------------------------------------------------------------
# ImageStats tests
# ---------------------------------------------------------------------------


class TestImageStats:
    """Test ImageStats dataclass defaults."""

    def test_defaults(self) -> None:
        stats = ImageStats()
        assert stats.total_images == 0
        assert stats.valid_images == 0
        assert stats.corrupt_images == 0
        assert stats.format_distribution == {}
        assert stats.resolutions == []
        assert stats.min_resolution is None
        assert stats.max_resolution is None
        assert stats.avg_width == 0.0
        assert stats.avg_height == 0.0
        assert stats.corrupt_files == []
        assert stats.warnings == []


# ---------------------------------------------------------------------------
# VisionValidator tests
# ---------------------------------------------------------------------------


class TestVisionValidator:
    """Test VisionValidator with mocked PIL."""

    def test_empty_image_list(self) -> None:
        validator = VisionValidator()
        stats = validator.validate_vision_dataset([], show_progress=False)
        assert stats.total_images == 0
        assert stats.valid_images == 0
        assert any("No images" in w for w in stats.warnings)

    def test_valid_images(self, tmp_path: Path) -> None:
        """Test validation with mock PIL images."""
        # Create fake image files
        img1 = tmp_path / "img1.jpg"
        img2 = tmp_path / "img2.png"
        img1.write_bytes(b"\xff\xd8\xff\xe0")
        img2.write_bytes(b"\x89PNG")

        mock_img = MagicMock()
        mock_img.format = "JPEG"
        mock_img.size = (224, 224)
        mock_img.__enter__ = MagicMock(return_value=mock_img)
        mock_img.__exit__ = MagicMock(return_value=False)

        mock_image_module = MagicMock()
        mock_image_module.open.return_value = mock_img

        with patch("forgeml.data.vision_loader._require_pil", return_value=mock_image_module):
            validator = VisionValidator()
            stats = validator.validate_vision_dataset([img1, img2], show_progress=False)

        assert stats.total_images == 2
        assert stats.valid_images == 2
        assert stats.corrupt_images == 0

    def test_corrupt_image_handling(self, tmp_path: Path) -> None:
        """Test that corrupt images are detected via PIL.Image.verify raising."""
        img1 = tmp_path / "corrupt.jpg"
        img1.write_bytes(b"\x00\x00\x00")

        mock_img = MagicMock()
        mock_img.format = "JPEG"
        mock_img.size = (100, 100)
        mock_img.verify.side_effect = Exception("Corrupt image data")
        mock_img.__enter__ = MagicMock(return_value=mock_img)
        mock_img.__exit__ = MagicMock(return_value=False)

        mock_image_module = MagicMock()
        mock_image_module.open.return_value = mock_img

        with patch("forgeml.data.vision_loader._require_pil", return_value=mock_image_module):
            validator = VisionValidator()
            stats = validator.validate_vision_dataset([img1], show_progress=False)

        assert stats.total_images == 1
        assert stats.corrupt_images == 1
        assert stats.valid_images == 0
        assert str(img1) in stats.corrupt_files
        assert any("corrupt" in w.lower() for w in stats.warnings)

    def test_small_dataset_warning(self, tmp_path: Path) -> None:
        """Very small datasets should produce a warning."""
        img = tmp_path / "single.jpg"
        img.write_bytes(b"\xff\xd8")

        mock_img = MagicMock()
        mock_img.format = "JPEG"
        mock_img.size = (64, 64)
        mock_img.__enter__ = MagicMock(return_value=mock_img)
        mock_img.__exit__ = MagicMock(return_value=False)

        mock_image_module = MagicMock()
        mock_image_module.open.return_value = mock_img

        with patch("forgeml.data.vision_loader._require_pil", return_value=mock_image_module):
            validator = VisionValidator()
            stats = validator.validate_vision_dataset([img], show_progress=False)

        assert any("small" in w.lower() or "Very small" in w for w in stats.warnings)

    def test_resolution_stats(self, tmp_path: Path) -> None:
        """Resolution statistics should be computed correctly."""
        img1 = tmp_path / "a.jpg"
        img2 = tmp_path / "b.jpg"
        img1.write_bytes(b"\xff\xd8")
        img2.write_bytes(b"\xff\xd8")

        mock_img1 = MagicMock()
        mock_img1.format = "JPEG"
        mock_img1.size = (100, 200)
        mock_img1.__enter__ = MagicMock(return_value=mock_img1)
        mock_img1.__exit__ = MagicMock(return_value=False)

        mock_img2 = MagicMock()
        mock_img2.format = "PNG"
        mock_img2.size = (300, 400)
        mock_img2.__enter__ = MagicMock(return_value=mock_img2)
        mock_img2.__exit__ = MagicMock(return_value=False)

        mock_image_module = MagicMock()
        mock_image_module.open.side_effect = [mock_img1, mock_img2]

        with patch("forgeml.data.vision_loader._require_pil", return_value=mock_image_module):
            validator = VisionValidator()
            stats = validator.validate_vision_dataset([img1, img2], show_progress=False)

        assert stats.avg_width == 200.0
        assert stats.avg_height == 300.0
        assert stats.min_resolution == (100, 200)
        assert stats.max_resolution == (300, 400)
        assert "JPEG" in stats.format_distribution
        assert "PNG" in stats.format_distribution


# ---------------------------------------------------------------------------
# VisionLoader tests
# ---------------------------------------------------------------------------


class TestVisionLoader:
    """Test VisionLoader with mocked filesystem."""

    def test_load_image_folder_with_classes(self, tmp_path: Path) -> None:
        """ImageFolder with class subdirectories."""
        # Create class directories with images
        cats = tmp_path / "cats"
        dogs = tmp_path / "dogs"
        cats.mkdir()
        dogs.mkdir()
        (cats / "cat1.jpg").write_bytes(b"\xff\xd8")
        (cats / "cat2.jpg").write_bytes(b"\xff\xd8")
        (dogs / "dog1.png").write_bytes(b"\x89PNG")

        loader = VisionLoader()

        # Mock PIL for validation
        mock_img = MagicMock()
        mock_img.format = "JPEG"
        mock_img.size = (224, 224)
        mock_img.__enter__ = MagicMock(return_value=mock_img)
        mock_img.__exit__ = MagicMock(return_value=False)

        mock_image_module = MagicMock()
        mock_image_module.open.return_value = mock_img

        with patch("forgeml.data.vision_loader._require_pil", return_value=mock_image_module):
            result = loader.load_vision_data(
                tmp_path, VisionDataFormat.IMAGE_FOLDER, validate=True, show_progress=False
            )

        assert "images" in result
        assert "annotations" in result
        assert "classes" in result
        assert len(result["images"]) == 3
        assert "cats" in result["classes"]
        assert "dogs" in result["classes"]
        assert len(result["annotations"]["labels"]) == 3

    def test_load_image_folder_flat(self, tmp_path: Path) -> None:
        """ImageFolder without class subdirectories (flat)."""
        (tmp_path / "img1.jpg").write_bytes(b"\xff\xd8")
        (tmp_path / "img2.png").write_bytes(b"\x89PNG")

        loader = VisionLoader()
        result = loader.load_vision_data(
            tmp_path, "image_folder", validate=False, show_progress=False
        )

        assert len(result["images"]) == 2
        assert result["classes"] == []
        assert result["annotations"]["labels"] == []

    def test_load_nonexistent_path_raises(self) -> None:
        loader = VisionLoader()
        with pytest.raises(ConfigError, match="does not exist"):
            loader.load_vision_data("/nonexistent/path", "image_folder", validate=False)

    def test_load_invalid_format_raises(self, tmp_path: Path) -> None:
        loader = VisionLoader()
        with pytest.raises(ConfigError, match="Unknown vision format"):
            loader.load_vision_data(str(tmp_path), "invalid_format", validate=False)

    def test_format_detection_image_folder(self, tmp_path: Path) -> None:
        """String format is correctly parsed to enum."""
        (tmp_path / "img.jpg").write_bytes(b"\xff\xd8")

        loader = VisionLoader()
        result = loader.load_vision_data(
            str(tmp_path), "image_folder", validate=False, show_progress=False
        )

        assert result["format"] == VisionDataFormat.IMAGE_FOLDER

    def test_format_detection_coco(self, tmp_path: Path) -> None:
        """String format coco is correctly parsed to enum."""
        import json

        ann_file = tmp_path / "annotations.json"
        ann_file.write_text(
            json.dumps({"images": [], "categories": [], "annotations": []}),
            encoding="utf-8",
        )

        loader = VisionLoader()
        result = loader.load_vision_data(str(ann_file), "coco", validate=False, show_progress=False)

        assert result["format"] == VisionDataFormat.COCO

    def test_format_detection_yolo(self, tmp_path: Path) -> None:
        """String format yolo is correctly parsed to enum."""
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        labels_dir = tmp_path / "labels"
        labels_dir.mkdir()

        loader = VisionLoader()
        result = loader.load_vision_data(str(tmp_path), "yolo", validate=False, show_progress=False)

        assert result["format"] == VisionDataFormat.YOLO

    def test_image_folder_not_dir_raises(self, tmp_path: Path) -> None:
        """ImageFolder format should fail if path is a file."""
        file_path = tmp_path / "not_a_dir.txt"
        file_path.write_text("not a dir")

        loader = VisionLoader()
        with pytest.raises(ConfigError, match="requires a directory"):
            loader.load_vision_data(str(file_path), "image_folder", validate=False)


# ---------------------------------------------------------------------------
# HF Dataset size utility tests
# ---------------------------------------------------------------------------


class TestFormatSize:
    """Test format_size helper function."""

    def test_bytes_formatting(self) -> None:
        assert format_size(500) == "500 bytes"

    def test_kb_formatting(self) -> None:
        assert format_size(5_000) == "5 KB"

    def test_mb_formatting(self) -> None:
        assert format_size(5_000_000) == "5 MB"

    def test_gb_formatting(self) -> None:
        assert format_size(5_000_000_000) == "5.0 GB"


class TestEstimateDatasetSize:
    """Test estimate_dataset_size function with mocks."""

    @patch("huggingface_hub.HfApi")
    @patch("datasets.load_dataset_builder")
    def test_estimate_from_size_in_bytes(self, mock_builder_fn, mock_hf) -> None:
        """Test size estimation when size_in_bytes is available."""
        mock_builder = MagicMock()
        mock_builder.info.size_in_bytes = 1_500_000_000
        mock_builder.info.splits = None
        mock_builder_fn.return_value = mock_builder

        size = estimate_dataset_size("test/dataset")

        assert size == 1_500_000_000

    @patch("huggingface_hub.HfApi")
    @patch("datasets.load_dataset_builder")
    def test_estimate_from_splits(self, mock_builder_fn, mock_hf) -> None:
        """Test size estimation from split info when size_in_bytes not available."""
        mock_builder = MagicMock()
        mock_builder.info.size_in_bytes = None

        mock_split1 = MagicMock()
        mock_split1.num_bytes = 500_000_000
        mock_split2 = MagicMock()
        mock_split2.num_bytes = 300_000_000

        mock_builder.info.splits = {
            "train": mock_split1,
            "test": mock_split2,
        }
        mock_builder_fn.return_value = mock_builder

        size = estimate_dataset_size("test/dataset")

        assert size == 800_000_000

    @patch("huggingface_hub.HfApi")
    @patch("datasets.load_dataset_builder")
    def test_estimate_none_when_no_info(self, mock_builder_fn, mock_hf) -> None:
        """Test returns None when no size info available."""
        mock_builder = MagicMock()
        mock_builder.info.size_in_bytes = None
        mock_builder.info.splits = {}
        mock_builder_fn.return_value = mock_builder

        # HfApi fallback also returns no useful size
        mock_hf_instance = MagicMock()
        mock_hf_instance.dataset_info.return_value = MagicMock(siblings=[])
        mock_hf.return_value = mock_hf_instance

        size = estimate_dataset_size("test/dataset")

        assert size is None

    @patch("huggingface_hub.HfApi")
    @patch("datasets.load_dataset_builder", side_effect=Exception("Failed"))
    def test_estimate_exception_returns_none(self, mock_builder_fn, mock_hf) -> None:
        """Test returns None when builder fails."""
        # HfApi fallback also fails
        mock_hf.return_value.dataset_info.side_effect = Exception("Also failed")

        size = estimate_dataset_size("test/dataset")

        assert size is None


# ---------------------------------------------------------------------------
# load_hf_vision_dataset tests
# ---------------------------------------------------------------------------


class TestLoadHFVisionDataset:
    """Test load_hf_vision_dataset function."""

    def test_successful_load(self) -> None:
        """Test successful dataset loading."""
        mock_dataset = MagicMock()
        mock_dataset.features = {"image": "Image", "label": "ClassLabel"}
        mock_dataset.__iter__ = MagicMock(return_value=iter([]))
        mock_dataset.__len__ = MagicMock(return_value=0)
        mock_dataset.column_names = ["image", "label"]

        with patch("forgeml.data.vision_loader._require_datasets") as mock_require_datasets:
            mock_datasets = MagicMock()
            mock_datasets.load_dataset.return_value = mock_dataset
            mock_require_datasets.return_value = mock_datasets

            with patch("forgeml.data.vision_loader.estimate_dataset_size", return_value=100_000):
                with patch("forgeml.data.vision_loader.extract_hf_vision_to_disk") as mock_extract:
                    mock_extract.return_value = (Path("/tmp/out"), [], [])

                    result = load_hf_vision_dataset("test/dataset", split="train")

        assert result["format"] == VisionDataFormat.IMAGE_FOLDER
        assert result["source"] == "hf:test/dataset"
        mock_datasets.load_dataset.assert_called_once()

    def test_load_with_subset(self) -> None:
        """Test loading with subset/config name."""
        mock_dataset = MagicMock()
        mock_dataset.__iter__ = MagicMock(return_value=iter([]))
        mock_dataset.__len__ = MagicMock(return_value=0)
        mock_dataset.column_names = ["image"]
        mock_dataset.features = {"image": "Image"}

        with patch("forgeml.data.vision_loader._require_datasets") as mock_require_datasets:
            mock_datasets = MagicMock()
            mock_datasets.load_dataset.return_value = mock_dataset
            mock_require_datasets.return_value = mock_datasets

            with patch("forgeml.data.vision_loader.estimate_dataset_size", return_value=None):
                with patch("forgeml.data.vision_loader.extract_hf_vision_to_disk") as mock_extract:
                    mock_extract.return_value = (Path("/tmp/out"), [], [])

                    load_hf_vision_dataset("test/dataset", subset="v1", split="validation")

        mock_datasets.load_dataset.assert_called_once_with(
            "test/dataset",
            "v1",
            split="validation",
            streaming=False,
            trust_remote_code=False,
        )

    def test_load_with_hf_token(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test loading with HF_TOKEN environment variable."""
        monkeypatch.setenv("HF_TOKEN", "hf_test_token")
        mock_dataset = MagicMock()
        mock_dataset.__iter__ = MagicMock(return_value=iter([]))
        mock_dataset.__len__ = MagicMock(return_value=0)
        mock_dataset.column_names = ["image"]
        mock_dataset.features = {"image": "Image"}

        with patch("forgeml.data.vision_loader._require_datasets") as mock_require_datasets:
            mock_datasets = MagicMock()
            mock_datasets.load_dataset.return_value = mock_dataset
            mock_require_datasets.return_value = mock_datasets

            with patch("forgeml.data.vision_loader.estimate_dataset_size", return_value=None):
                with patch("forgeml.data.vision_loader.extract_hf_vision_to_disk") as mock_extract:
                    mock_extract.return_value = (Path("/tmp/out"), [], [])

                    load_hf_vision_dataset("test/dataset")

        call_kwargs = mock_datasets.load_dataset.call_args[1]
        assert call_kwargs.get("token") == "hf_test_token"

    def test_gated_dataset_error(self) -> None:
        """Test proper error message for gated datasets."""
        with patch("forgeml.data.vision_loader._require_datasets") as mock_require_datasets:
            mock_datasets = MagicMock()
            mock_datasets.load_dataset.side_effect = Exception("401 Client Error: Unauthorized")
            mock_require_datasets.return_value = mock_datasets

            with pytest.raises(NetworkError, match="gated"):
                load_hf_vision_dataset("private/dataset")

    def test_max_samples_limit(self) -> None:
        """Test that max_samples limits the dataset via stratified selection."""
        mock_dataset = MagicMock()
        mock_dataset.__len__ = MagicMock(return_value=100)
        mock_dataset.__iter__ = MagicMock(return_value=iter([]))
        mock_dataset.column_names = ["image", "label"]
        mock_dataset.features = {"image": "Image", "label": "Value"}

        # Create a properly configured mock for select
        mock_subset = MagicMock()
        mock_subset.__iter__ = MagicMock(return_value=iter([]))
        mock_subset.__len__ = MagicMock(return_value=10)
        mock_subset.column_names = ["image", "label"]
        mock_subset.features = {"image": "Image", "label": "Value"}
        mock_dataset.select.return_value = mock_subset

        # Simulate labels for stratified selection
        mock_dataset.__getitem__ = MagicMock(return_value=[0] * 50 + [1] * 50)

        with patch("forgeml.data.vision_loader._require_datasets") as mock_require_datasets:
            mock_datasets = MagicMock()
            mock_datasets.load_dataset.return_value = mock_dataset
            mock_require_datasets.return_value = mock_datasets

            with patch("forgeml.data.vision_loader.estimate_dataset_size", return_value=None):
                with patch("forgeml.data.vision_loader.extract_hf_vision_to_disk") as mock_extract:
                    mock_extract.return_value = (Path("/tmp/out"), [], [])

                    load_hf_vision_dataset("test/dataset", max_samples=10)

        # Should call select (stratified, not sequential range)
        mock_dataset.select.assert_called_once()


# ---------------------------------------------------------------------------
# VisionLoader HF dataset integration tests
# ---------------------------------------------------------------------------


class TestVisionLoaderHFDatasets:
    """Test VisionLoader with HF dataset integration."""

    def test_load_hf_dataset_requires_name(self) -> None:
        """Test that source_type='hf' requires dataset_name."""
        loader = VisionLoader()
        with pytest.raises(ConfigError, match="dataset_name is required"):
            loader.load_vision_data(source_type="hf", validate=False)

    def test_load_hf_tracks_temp_directory(self) -> None:
        """Test that HF dataset loading creates and tracks temp directory."""
        loader = VisionLoader()

        # Create a proper mock dataset with required attributes
        mock_dataset = MagicMock()
        mock_dataset.__iter__ = MagicMock(return_value=iter([]))
        mock_dataset.__len__ = MagicMock(return_value=0)
        mock_dataset.column_names = ["image"]
        mock_dataset.features = {}

        with patch("forgeml.data.vision_loader._require_datasets") as mock_require_datasets:
            mock_datasets = MagicMock()
            mock_datasets.load_dataset.return_value = mock_dataset
            mock_require_datasets.return_value = mock_datasets

            with patch("forgeml.data.vision_loader.estimate_dataset_size", return_value=1000):
                with patch(
                    "forgeml.data.vision_loader.extract_images_from_hf_dataset"
                ) as mock_extract:
                    mock_extract.return_value = ([], [])
                    with patch("tempfile.mkdtemp", return_value="/tmp/forgeml_test"):
                        loader.load_vision_data(
                            source_type="hf",
                            dataset_name="test/dataset",
                            validate=False,
                            yes=True,
                        )

        assert loader._temp_dir is not None
        assert loader._temp_dir == Path("/tmp/forgeml_test")

    def test_cleanup_removes_temp_directory(self, tmp_path: Path) -> None:
        """Test cleanup method removes temp directory."""
        loader = VisionLoader()
        temp_dir = tmp_path / "hf_temp"
        temp_dir.mkdir()
        (temp_dir / "test.jpg").write_bytes(b"test")

        loader._temp_dir = temp_dir
        loader.cleanup()

        assert not temp_dir.exists()
        assert loader._temp_dir is None

    def test_unknown_source_type_raises(self) -> None:
        """Test that unknown source_type raises ConfigError."""
        loader = VisionLoader()
        with pytest.raises(ConfigError, match="Unknown source_type"):
            loader.load_vision_data(source_type="unknown", validate=False)

    def test_source_type_path_requires_path(self) -> None:
        """Test that source_type='path' requires path parameter."""
        loader = VisionLoader()
        with pytest.raises(ConfigError, match="path is required"):
            loader.load_vision_data(source_type="path", validate=False)


# ---------------------------------------------------------------------------
# extract_images_from_hf_dataset tests (via load_hf_vision_dataset integration)
# ---------------------------------------------------------------------------


class TestExtractImagesFromHFDataset:
    """Test image extraction from HF datasets."""

    def test_extraction_creates_files(self, tmp_path: Path) -> None:
        """Test that extraction creates image files."""
        from forgeml.data.vision_loader import extract_images_from_hf_dataset

        # Create mock PIL image
        mock_img = MagicMock()
        mock_img.mode = "RGB"
        mock_img.convert.return_value = mock_img
        mock_img.save = MagicMock()

        # Create mock dataset
        mock_dataset = MagicMock()
        mock_dataset.column_names = ["image", "label"]
        mock_dataset.features = {}
        mock_dataset.__iter__ = MagicMock(
            return_value=iter([{"image": mock_img, "label": 0}, {"image": mock_img, "label": 1}])
        )
        mock_dataset.__len__ = MagicMock(return_value=2)

        with patch("forgeml.data.vision_loader._require_pil"):
            image_paths, labels = extract_images_from_hf_dataset(
                mock_dataset,  # type: ignore[arg-type]
                tmp_path,
                image_column="image",
                label_column="label",
            )

        assert len(image_paths) == 2
        assert len(labels) == 2
        assert labels == [0, 1]

    def test_extraction_missing_column(self, tmp_path: Path) -> None:
        """Test error when image column not found."""
        from forgeml.data.vision_loader import extract_images_from_hf_dataset

        mock_dataset = MagicMock()
        mock_dataset.column_names = ["img", "label"]

        with patch("forgeml.data.vision_loader._require_pil"):
            with pytest.raises(ConfigError, match="not found"):
                extract_images_from_hf_dataset(
                    mock_dataset,  # type: ignore[arg-type]
                    tmp_path,
                    image_column="image",
                    label_column="label",
                )


# ---------------------------------------------------------------------------
# Regression tests for Bug 2 & 3 fixes
# ---------------------------------------------------------------------------


class TestLabelColumnPassthrough:
    """Regression tests: label_column must be forwarded through the call chain."""

    def test_load_hf_dataset_passes_label_column(self) -> None:
        """_load_hf_dataset() must pass label_column='label' to load_hf_vision_dataset()."""
        loader = VisionLoader()

        with (
            patch("forgeml.data.vision_loader.estimate_dataset_size", return_value=100),
            patch("forgeml.data.vision_loader.load_hf_vision_dataset") as mock_load,
        ):
            mock_load.return_value = {
                "images": [],
                "annotations": {"labels": []},
                "classes": [],
                "format": VisionDataFormat.IMAGE_FOLDER,
                "temp_dir": None,
                "data_dir": None,
                "source": "hf:test/ds",
            }

            loader.load_vision_data(
                source_type="hf",
                dataset_name="test/ds",
                validate=False,
                yes=True,
            )

        call_kwargs = mock_load.call_args[1]
        assert call_kwargs["label_column"] == "label"


class TestClassExtractionFromFeatures:
    """Regression tests: class names should be extracted from HF dataset features."""

    def test_classes_from_original_features(self) -> None:
        """Classes should be extracted from original features even after .take()."""
        # Mock a ClassLabel feature with .names
        mock_feature = MagicMock()
        mock_feature.names = ["cat", "dog", "bird"]

        mock_dataset = MagicMock()
        mock_dataset.features = {"image": "Image", "label": mock_feature}
        mock_dataset.__iter__ = MagicMock(return_value=iter([]))
        mock_dataset.__len__ = MagicMock(return_value=0)
        mock_dataset.column_names = ["image", "label"]

        with patch("forgeml.data.vision_loader._require_datasets") as mock_req:
            mock_ds_lib = MagicMock()
            mock_ds_lib.load_dataset.return_value = mock_dataset
            mock_req.return_value = mock_ds_lib

            with patch("forgeml.data.vision_loader.extract_hf_vision_to_disk") as mock_extract:
                mock_extract.return_value = (Path("/tmp/out"), [], [])

                result = load_hf_vision_dataset("test/ds", split="train", label_column="label")

        assert result["classes"] == ["cat", "dog", "bird"]

    def test_fallback_classes_from_labels(self) -> None:
        """When features lack .names, classes should be derived from extracted labels."""
        mock_dataset = MagicMock()
        mock_dataset.features = {"image": "Image", "label": "Value"}
        mock_dataset.__iter__ = MagicMock(return_value=iter([]))
        mock_dataset.__len__ = MagicMock(return_value=0)
        mock_dataset.column_names = ["image", "label"]

        with patch("forgeml.data.vision_loader._require_datasets") as mock_req:
            mock_ds_lib = MagicMock()
            mock_ds_lib.load_dataset.return_value = mock_dataset
            mock_req.return_value = mock_ds_lib

            with patch("forgeml.data.vision_loader.extract_hf_vision_to_disk") as mock_extract:
                # extract_hf_vision_to_disk now returns string labels
                mock_extract.return_value = (
                    Path("/tmp/out"),
                    [Path("/fake/img1.jpg"), Path("/fake/img2.jpg")],
                    ["class_0", "class_2"],
                )

                result = load_hf_vision_dataset("test/ds", split="train", label_column="label")

        assert result["classes"] == ["class_0", "class_2"]

    def test_no_fallback_when_no_labels(self) -> None:
        """Fallback should not create classes when extraction returns no labels."""
        mock_dataset = MagicMock()
        mock_dataset.features = {"image": "Image"}
        mock_dataset.__iter__ = MagicMock(return_value=iter([]))
        mock_dataset.__len__ = MagicMock(return_value=0)
        mock_dataset.column_names = ["image"]

        with patch("forgeml.data.vision_loader._require_datasets") as mock_req:
            mock_ds_lib = MagicMock()
            mock_ds_lib.load_dataset.return_value = mock_dataset
            mock_req.return_value = mock_ds_lib

            with patch("forgeml.data.vision_loader.extract_hf_vision_to_disk") as mock_extract:
                mock_extract.return_value = (
                    Path("/tmp/out"),
                    [Path("/fake/img1.jpg")],
                    [],
                )

                result = load_hf_vision_dataset("test/ds", split="train", label_column="label")

        assert result["classes"] == []


class TestPersistentExtraction:
    """Regression tests: images should extract to output_dir, not temp."""

    def test_output_dir_used_when_provided(self, tmp_path: Path) -> None:
        """When output_dir is given, images should extract there (not temp)."""
        out = tmp_path / "my_data"

        mock_dataset = MagicMock()
        mock_dataset.features = {"image": "Image"}
        mock_dataset.__iter__ = MagicMock(return_value=iter([]))
        mock_dataset.__len__ = MagicMock(return_value=0)
        mock_dataset.column_names = ["image"]

        with patch("forgeml.data.vision_loader._require_datasets") as mock_req:
            mock_ds_lib = MagicMock()
            mock_ds_lib.load_dataset.return_value = mock_dataset
            mock_req.return_value = mock_ds_lib

            with patch("forgeml.data.vision_loader.extract_hf_vision_to_disk") as mock_extract:
                mock_extract.return_value = (out, [], [])

                result = load_hf_vision_dataset("test/ds", split="train", output_dir=out)

        assert result["data_dir"] == out
        assert result["temp_dir"] is None
        # extract_hf_vision_to_disk should have been called with out
        extract_call_args = mock_extract.call_args
        assert extract_call_args[0][1] == out

    def test_temp_dir_used_when_no_output_dir(self) -> None:
        """When output_dir is None, a temp directory should be used."""
        mock_dataset = MagicMock()
        mock_dataset.features = {"image": "Image"}
        mock_dataset.__iter__ = MagicMock(return_value=iter([]))
        mock_dataset.__len__ = MagicMock(return_value=0)
        mock_dataset.column_names = ["image"]

        with patch("forgeml.data.vision_loader._require_datasets") as mock_req:
            mock_ds_lib = MagicMock()
            mock_ds_lib.load_dataset.return_value = mock_dataset
            mock_req.return_value = mock_ds_lib

            with patch("forgeml.data.vision_loader.extract_hf_vision_to_disk") as mock_extract:
                mock_extract.return_value = (Path("/tmp/forgeml_test"), [], [])

                result = load_hf_vision_dataset("test/ds", split="train", output_dir=None)

        assert result["temp_dir"] is not None
        assert result["data_dir"] is not None

    def test_loader_output_dir_forwarded(self, tmp_path: Path) -> None:
        """VisionLoader.load_vision_data should forward output_dir to _load_hf_dataset."""
        out = tmp_path / "persistent"
        loader = VisionLoader()

        with (
            patch("forgeml.data.vision_loader.estimate_dataset_size", return_value=100),
            patch("forgeml.data.vision_loader.load_hf_vision_dataset") as mock_load,
        ):
            mock_load.return_value = {
                "images": [],
                "annotations": {"labels": []},
                "classes": [],
                "format": VisionDataFormat.IMAGE_FOLDER,
                "temp_dir": None,
                "data_dir": out,
                "source": "hf:test/ds",
            }

            loader.load_vision_data(
                source_type="hf",
                dataset_name="test/ds",
                validate=False,
                yes=True,
                output_dir=out,
            )

        call_kwargs = mock_load.call_args[1]
        assert call_kwargs["output_dir"] == out


# ---------------------------------------------------------------------------
# Stratified sampling tests
# ---------------------------------------------------------------------------


class TestStratifiedSelect:
    """Test _stratified_select for non-streaming datasets."""

    def test_balanced_selection(self) -> None:
        """Stratified select should sample proportionally from each class."""
        mock_dataset = MagicMock()
        # 50 samples of class 0, 50 of class 1
        mock_dataset.column_names = ["image", "label"]
        mock_dataset.__getitem__ = MagicMock(return_value=[0] * 50 + [1] * 50)
        mock_dataset.__len__ = MagicMock(return_value=100)

        mock_subset = MagicMock()
        mock_dataset.select.return_value = mock_subset

        _stratified_select(mock_dataset, 10, "label")

        # Should call select with indices from both classes
        call_args = mock_dataset.select.call_args[0][0]
        assert len(call_args) == 10
        # First 5 should be from class 0 (indices 0-4), next 5 from class 1 (indices 50-54)
        assert all(i < 50 for i in call_args[:5])
        assert all(i >= 50 for i in call_args[5:])

    def test_no_label_column_fallback(self) -> None:
        """Should fall back to sequential when label_column is None."""
        mock_dataset = MagicMock()
        mock_dataset.column_names = ["image"]
        mock_dataset.__len__ = MagicMock(return_value=100)

        mock_subset = MagicMock()
        mock_dataset.select.return_value = mock_subset

        _stratified_select(mock_dataset, 10, None)

        mock_dataset.select.assert_called_once_with(range(10))

    def test_missing_label_column_fallback(self) -> None:
        """Should fall back to sequential when label_column not in columns."""
        mock_dataset = MagicMock()
        mock_dataset.column_names = ["image"]
        mock_dataset.__len__ = MagicMock(return_value=100)

        mock_subset = MagicMock()
        mock_dataset.select.return_value = mock_subset

        _stratified_select(mock_dataset, 10, "label")

        mock_dataset.select.assert_called_once_with(range(10))

    def test_max_samples_less_than_dataset(self) -> None:
        """Result should not exceed max_samples even with many classes."""
        mock_dataset = MagicMock()
        mock_dataset.column_names = ["image", "label"]
        # 10 classes, 10 samples each
        labels = []
        for c in range(10):
            labels.extend([c] * 10)
        mock_dataset.__getitem__ = MagicMock(return_value=labels)
        mock_dataset.__len__ = MagicMock(return_value=100)

        mock_subset = MagicMock()
        mock_dataset.select.return_value = mock_subset

        _stratified_select(mock_dataset, 5, "label")

        call_args = mock_dataset.select.call_args[0][0]
        assert len(call_args) == 5


class TestStratifiedTake:
    """Test _stratified_take for streaming datasets."""

    def test_collects_from_multiple_classes(self) -> None:
        """Should collect samples from multiple classes."""
        samples = [{"image": f"img_{i}", "label": i % 3} for i in range(30)]
        mock_dataset = MagicMock()
        # shuffle returns a dataset that iterates over shuffled samples
        mock_shuffled = MagicMock()
        mock_shuffled.__iter__ = MagicMock(return_value=iter(samples))
        mock_dataset.shuffle = MagicMock(return_value=mock_shuffled)

        result = _stratified_take(mock_dataset, 9, "label", min_per_class=3)

        assert len(result) == 9
        # Check all 3 classes represented
        labels = [r["label"] for r in result]
        assert set(labels) == {0, 1, 2}

    def test_no_label_column_falls_back(self) -> None:
        """Should fall back to take() when label_column is None."""
        mock_dataset = MagicMock()
        mock_take = MagicMock(return_value=[{"image": "x"}] * 5)
        mock_dataset.take = mock_take

        result = _stratified_take(mock_dataset, 5, None)

        assert len(result) == 5
        mock_dataset.take.assert_called_once_with(5)

    def test_min_per_class_respected(self) -> None:
        """Each class should have at least min_per_class samples."""
        # All class 0 first, then class 1
        samples = [{"image": f"img_{i}", "label": 0} for i in range(20)]
        samples += [{"image": f"img_{i + 20}", "label": 1} for i in range(20)]
        mock_dataset = MagicMock()
        # shuffle returns a dataset that iterates over the same samples
        mock_shuffled = MagicMock()
        mock_shuffled.__iter__ = MagicMock(return_value=iter(samples))
        mock_dataset.shuffle = MagicMock(return_value=mock_shuffled)

        result = _stratified_take(mock_dataset, 10, "label", min_per_class=3)

        labels = [r["label"] for r in result]
        assert labels.count(0) >= 3
        assert labels.count(1) >= 3


# ---------------------------------------------------------------------------
# ImageFolder extraction with class names
# ---------------------------------------------------------------------------


class TestExtractHFVisionToDisk:
    """Test extract_hf_vision_to_disk with class name resolution."""

    def test_creates_class_subdirectories(self, tmp_path: Path) -> None:
        """Should create class subdirectories named by resolved class names."""
        mock_img = MagicMock()
        mock_img.format = "JPEG"
        mock_img.save = MagicMock()

        samples = [
            {"image": mock_img, "label": 0},
            {"image": mock_img, "label": 1},
            {"image": mock_img, "label": 0},
        ]

        with patch("forgeml.data.vision_loader._require_pil"):
            _, paths, labels = extract_hf_vision_to_disk(
                samples,  # type: ignore[arg-type]
                tmp_path,
                class_names=["cat", "dog"],
            )

        assert len(paths) == 3
        assert len(labels) == 3
        # All labels should be strings
        assert all(isinstance(lbl, str) for lbl in labels)
        assert labels.count("cat") == 2
        assert labels.count("dog") == 1
        # Directories should exist
        assert (tmp_path / "cat").exists()
        assert (tmp_path / "dog").exists()

    def test_fallback_class_names(self, tmp_path: Path) -> None:
        """Without class_names, should fall back to class_N format."""
        mock_img = MagicMock()
        mock_img.format = "JPEG"
        mock_img.save = MagicMock()

        samples = [
            {"image": mock_img, "label": 5},
            {"image": mock_img, "label": 10},
        ]

        with patch("forgeml.data.vision_loader._require_pil"):
            _, paths, labels = extract_hf_vision_to_disk(
                samples,  # type: ignore[arg-type]
                tmp_path,
            )

        assert "class_5" in labels
        assert "class_10" in labels
        assert (tmp_path / "class_5").exists()
        assert (tmp_path / "class_10").exists()

    def test_string_labels_returned(self, tmp_path: Path) -> None:
        """Labels returned should always be strings, not ints."""
        mock_img = MagicMock()
        mock_img.format = "PNG"
        mock_img.save = MagicMock()

        samples = [
            {"image": mock_img, "label": 0},
        ]

        with patch("forgeml.data.vision_loader._require_pil"):
            _, _, labels = extract_hf_vision_to_disk(
                samples,  # type: ignore[arg-type]
                tmp_path,
                class_names=["n01532829"],
            )

        assert labels == ["n01532829"]
        assert isinstance(labels[0], str)


# ---------------------------------------------------------------------------
# min_per_class config field test
# ---------------------------------------------------------------------------


class TestMinPerClassConfig:
    """Test that min_per_class is accepted in DatasetConfig."""

    def test_min_per_class_field(self) -> None:
        """DatasetConfig should accept min_per_class."""
        from forgeml.config.models import DatasetConfig

        cfg = DatasetConfig(min_per_class=10, max_samples=1000)
        assert cfg.min_per_class == 10
        assert cfg.max_samples == 1000

    def test_min_per_class_default_none(self) -> None:
        """min_per_class should default to None."""
        from forgeml.config.models import DatasetConfig

        cfg = DatasetConfig()
        assert cfg.min_per_class is None


# ---------------------------------------------------------------------------
# _stratified_take shuffle + num_classes tests
# ---------------------------------------------------------------------------


class TestStratifiedTakeShuffle:
    """Test that _stratified_take shuffles and discovers more classes."""

    def test_sorted_data_discovers_many_classes(self) -> None:
        """Sorted data should still discover many classes via shuffle."""
        # Create sorted data: 100 samples per class, 20 classes
        samples = []
        for cls in range(20):
            for i in range(100):
                samples.append({"image": f"img_{cls}_{i}", "label": cls})
        # With old 3x scan limit (300) on sorted data, only ~3 classes found
        # With shuffle + 10x limit, should find many more
        mock_dataset = MagicMock()
        # Simulate shuffle returning a shuffled version
        shuffled = list(samples)
        import random as _rng

        _rng.Random(42).shuffle(shuffled)
        mock_shuffled = MagicMock()
        mock_shuffled.__iter__ = MagicMock(return_value=iter(shuffled))
        mock_dataset.shuffle = MagicMock(return_value=mock_shuffled)

        result = _stratified_take(mock_dataset, 100, "label", min_per_class=1)

        # Should discover many classes (not just the first few from sorted data)
        labels = {r["label"] for r in result}
        assert len(labels) > 6, f"Expected >6 classes, got {len(labels)}: {labels}"

    def test_num_classes_limits_output(self) -> None:
        """num_classes should limit how many classes appear in output."""
        samples = []
        for cls in range(20):
            for i in range(10):
                samples.append({"image": f"img_{cls}_{i}", "label": cls})
        mock_dataset = MagicMock()
        mock_dataset.__iter__ = MagicMock(return_value=iter(samples))
        # shuffle raises to test fallback
        mock_dataset.shuffle = MagicMock(side_effect=AttributeError)

        result = _stratified_take(mock_dataset, 50, "label", num_classes=5)

        labels = {r["label"] for r in result}
        assert len(labels) == 5


class TestStratifiedSelectNumClasses:
    """Test _stratified_select num_classes parameter."""

    def test_num_classes_limits_classes(self) -> None:
        """num_classes should limit the number of classes selected."""
        mock_dataset = MagicMock()
        mock_dataset.column_names = ["image", "label"]
        # 10 classes, 10 samples each
        labels = []
        for c in range(10):
            labels.extend([c] * 10)
        mock_dataset.__getitem__ = MagicMock(return_value=labels)
        mock_dataset.__len__ = MagicMock(return_value=100)
        mock_subset = MagicMock()
        mock_dataset.select.return_value = mock_subset

        _stratified_select(mock_dataset, 50, "label", num_classes=3)

        call_args = mock_dataset.select.call_args[0][0]
        # Max 50 samples, from only 3 classes
        assert len(call_args) <= 50
        # Check only 3 classes worth of indices
        class_set = set()
        for idx in call_args:
            class_set.add(labels[idx])
        assert len(class_set) == 3


# ---------------------------------------------------------------------------
# _split_vision_data tests
# ---------------------------------------------------------------------------


class TestSplitVisionData:
    """Test _split_vision_data stratified splitting."""

    def test_basic_split(self) -> None:
        """Should split data into train and val with correct sizes."""
        from forgeml.data.vision_loader import _split_vision_data

        data = {
            "images": [f"img_{i}" for i in range(100)],
            "annotations": {"labels": [f"class_{i % 5}" for i in range(100)]},
            "classes": [f"class_{i}" for i in range(5)],
        }

        train, val = _split_vision_data(data, 0.2)

        total = len(train["images"]) + len(val["images"])
        assert total == 100
        assert len(val["images"]) > 0
        assert len(train["images"]) > len(val["images"])

    def test_maintains_class_balance(self) -> None:
        """Both train and val should contain all classes."""
        from forgeml.data.vision_loader import _split_vision_data

        data = {
            "images": [f"img_{i}" for i in range(100)],
            "annotations": {"labels": [f"class_{i % 5}" for i in range(100)]},
            "classes": [f"class_{i}" for i in range(5)],
        }

        train, val = _split_vision_data(data, 0.2)

        train_classes = set(train["annotations"]["labels"])
        val_classes = set(val["annotations"]["labels"])
        assert len(train_classes) == 5
        assert len(val_classes) == 5

    def test_no_labels_random_split(self) -> None:
        """Without labels, should do a random split."""
        from forgeml.data.vision_loader import _split_vision_data

        data = {
            "images": [f"img_{i}" for i in range(50)],
            "annotations": {"labels": []},
            "classes": [],
        }

        train, val = _split_vision_data(data, 0.2)

        total = len(train["images"]) + len(val["images"])
        assert total == 50

    def test_deterministic_with_seed(self) -> None:
        """Same seed should produce identical splits."""
        from forgeml.data.vision_loader import _split_vision_data

        data = {
            "images": [f"img_{i}" for i in range(100)],
            "annotations": {"labels": [f"class_{i % 5}" for i in range(100)]},
            "classes": [f"class_{i}" for i in range(5)],
        }

        train1, val1 = _split_vision_data(data, 0.2, seed=42)
        train2, val2 = _split_vision_data(data, 0.2, seed=42)

        assert train1["images"] == train2["images"]
        assert val1["images"] == val2["images"]
