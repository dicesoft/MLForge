"""Vision data loading, format definitions, and validation.

Handles ImageFolder, COCO JSON, and YOLO annotation formats.
Also supports HuggingFace Hub vision datasets.
Heavy dependencies (PIL, torchvision, datasets) are lazy-imported.
"""

from __future__ import annotations

import enum
import json
import logging
import os
import random
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from forgeml.exceptions import BackendError, ConfigError, NetworkError

if TYPE_CHECKING:
    from datasets import Dataset

from forgeml.data.size_utils import (
    DEFAULT_HF_SIZE_THRESHOLD_BYTES,
    estimate_dataset_size,
    format_size,
)

logger = logging.getLogger(__name__)

# Lazy import GatedRepoError — may not exist in older huggingface_hub versions
try:
    from huggingface_hub.errors import GatedRepoError
except ImportError:
    GatedRepoError = None  # type: ignore[assignment,misc]


def load_hf_vision_dataset_with_size_check(
    dataset_name: str,
    subset: str | None = None,
    split: str = "train",
    size_threshold_bytes: int = DEFAULT_HF_SIZE_THRESHOLD_BYTES,
    yes: bool = False,
    confirm_callback: Any | None = None,
    trust_remote_code: bool = False,
) -> tuple[Dataset, int | None]:
    """Load a vision dataset from HuggingFace Hub with size checking.

    Downloads the dataset and extracts images to a temporary cache directory.
    Supports datasets with 'image' column (PIL Images) and 'label' column.

    Args:
        dataset_name: Name of the dataset on HF Hub (e.g., 'org/dataset').
        subset: Optional subset/config name for the dataset.
        split: Dataset split to load (default: 'train').
        size_threshold_bytes: Size threshold for prompting approval (default: 1GB).
        yes: If True, skip confirmation prompt.
        confirm_callback: Optional callback function(size_str) -> bool for confirmation.
                         If not provided and size exceeds threshold, warns but proceeds.

    Returns:
        Tuple of (loaded dataset, size_in_bytes or None).

    Raises:
        BackendError: If the datasets library is not available.
        NetworkError: If HF hub download fails.
        ConfigError: If the dataset cannot be loaded.
    """
    import importlib.util

    if importlib.util.find_spec("datasets") is None:
        raise BackendError(
            "The 'datasets' package is required for HuggingFace dataset loading. "
            "Install with: pip install datasets"
        )

    from datasets import load_dataset

    # Check dataset size before downloading
    dataset_size = estimate_dataset_size(dataset_name, subset)

    if dataset_size and dataset_size > size_threshold_bytes and not yes:
        size_str = format_size(dataset_size)
        logger.warning(
            "Dataset '%s' is approximately %s. "
            "Large downloads may take significant time and bandwidth.",
            dataset_name,
            size_str,
        )

        if confirm_callback:
            proceed = confirm_callback(size_str)
            if not proceed:
                raise ConfigError(f"Download cancelled by user for dataset: {dataset_name}")

    # Load the dataset
    logger.info("Loading vision dataset '%s' from HuggingFace Hub", dataset_name)

    try:
        kwargs: dict[str, Any] = {"split": split, "trust_remote_code": trust_remote_code}
        hf_token = os.environ.get("HF_TOKEN")
        if hf_token:
            kwargs["token"] = hf_token

        ds = load_dataset(dataset_name, subset, **kwargs)
    except Exception as exc:
        # Check for GatedRepoError directly (preferred), fall back to string matching
        is_gated = GatedRepoError is not None and isinstance(exc, GatedRepoError)
        if not is_gated:
            error_msg = str(exc)
            is_gated = "gated" in error_msg.lower() or "401" in error_msg or "403" in error_msg
        if is_gated:
            raise NetworkError(
                f"Access denied for dataset '{dataset_name}'. This may be a gated dataset.\n"
                "Set the HF_TOKEN environment variable with a valid HuggingFace token:\n"
                "  export HF_TOKEN=hf_..."
            ) from exc
        raise NetworkError(f"Failed to load dataset '{dataset_name}': {exc}") from exc

    # Validate that this looks like a vision dataset
    if hasattr(ds, "features"):
        feature_names = list(ds.features.keys())
        has_image_column = any(col in feature_names for col in ["image", "img", "pixel_values"])
        if not has_image_column:
            logger.warning(
                "Dataset '%s' may not be a vision dataset. "
                "Expected column 'image', 'img', or 'pixel_values'. Found: %s",
                dataset_name,
                feature_names,
            )

    return ds, dataset_size


def extract_hf_vision_to_disk(
    dataset: Dataset,
    output_dir: Path,
    image_column: str = "image",
    label_column: str = "label",
    class_names: list[str] | None = None,
    show_progress: bool = True,
) -> tuple[Path, list[Path], list[str]]:
    """Extract a HuggingFace vision dataset to disk in ImageFolder format.

    Creates class subdirectories (e.g. ``output_dir/n01532829/000000.jpg``)
    so the result is compatible with torchvision ``ImageFolder``.

    Args:
        dataset: Loaded HuggingFace dataset with image column.  May also
            be a plain ``list[dict]`` produced by ``_stratified_take()``.
        output_dir: Directory to extract images to.
        image_column: Name of the column containing PIL Images.
        label_column: Name of the column containing labels.
        class_names: Optional list of resolved class names indexed by
            integer label.  When provided, integer labels are mapped to
            human-readable names (e.g. ``0 → "n01532829"``).

    Returns:
        Tuple of (output_dir, list_of_image_paths, list_of_string_labels).
    """
    _require_pil()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine actual column names
    if hasattr(dataset, "features"):
        feature_names = list(dataset.features.keys())
        # Auto-detect image column
        if image_column not in feature_names:
            for col in ["image", "img", "pixel_values"]:
                if col in feature_names:
                    image_column = col
                    break

    num_items = len(dataset) if hasattr(dataset, "__len__") else "?"
    logger.info("Extracting %s samples to %s", num_items, output_dir)

    # Group by class if label column exists
    samples_by_class: dict[str, list[tuple[int, Any]]] = {}

    for idx, item in enumerate(dataset):
        img = (
            item.get(image_column) if isinstance(item, dict) else getattr(item, image_column, None)
        )
        label = (
            item.get(label_column) if isinstance(item, dict) else getattr(item, label_column, None)
        )

        if img is None:
            continue

        # Convert label to string class name using resolved names
        if label is None:
            class_name = "images"
        elif isinstance(label, int) and class_names and label < len(class_names):
            class_name = class_names[label]
        elif isinstance(label, int):
            class_name = f"class_{label}"
        else:
            class_name = str(label)

        if class_name not in samples_by_class:
            samples_by_class[class_name] = []
        samples_by_class[class_name].append((idx, img))

    # Write images to class directories
    all_image_paths: list[Path] = []
    all_labels: list[str] = []
    total_extracted = 0

    if show_progress:
        from rich.progress import Progress, SpinnerColumn, TextColumn

        _extraction_progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]Extracting images..."),
            TextColumn("{task.completed} extracted"),
            transient=True,
        )
        _extraction_progress.start()
        _ext_task = _extraction_progress.add_task("Extracting", total=None)

    for class_name, samples in samples_by_class.items():
        class_dir = output_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)

        for idx, img in samples:
            try:
                out_path: Path | None = None
                if hasattr(img, "save"):
                    # PIL Image
                    ext = _get_image_extension(img)
                    out_path = class_dir / f"{idx:06d}{ext}"
                    img.save(out_path)
                    total_extracted += 1
                elif isinstance(img, str) and os.path.isfile(img):
                    # File path - copy
                    src_path = Path(img)
                    out_path = class_dir / f"{idx:06d}{src_path.suffix}"
                    shutil.copy2(src_path, out_path)
                    total_extracted += 1

                if out_path is not None:
                    all_image_paths.append(out_path)
                    all_labels.append(class_name)
                    if show_progress:
                        _extraction_progress.update(_ext_task, advance=1)
            except Exception as exc:
                logger.warning("Failed to extract image %d: %s", idx, exc)

    if show_progress:
        _extraction_progress.stop()

    logger.info("Extracted %d images to %s", total_extracted, output_dir)
    return output_dir, all_image_paths, all_labels


def _get_image_extension(img: Any) -> str:
    """Get appropriate file extension for a PIL Image."""
    format_to_ext = {
        "JPEG": ".jpg",
        "PNG": ".png",
        "GIF": ".gif",
        "BMP": ".bmp",
        "TIFF": ".tiff",
        "WEBP": ".webp",
    }
    img_format = img.format if hasattr(img, "format") else None
    return format_to_ext.get(img_format, ".jpg")


def _stratified_select(
    dataset: "Dataset",  # noqa: UP037
    max_samples: int,
    label_column: str | None,
    num_classes: int | None = None,
) -> "Dataset":  # noqa: UP037
    """Select max_samples with proportional class representation.

    For non-streaming datasets that support random access via ``select()``.
    Groups indices by class label, allocates proportionally, then selects.

    Args:
        dataset: A HuggingFace ``Dataset`` (non-streaming).
        max_samples: Target number of samples to select.
        label_column: Name of the label column.  If ``None`` or missing,
            falls back to sequential selection.
        num_classes: If set, limit to this many classes (randomly selected).

    Returns:
        A subset of the dataset with balanced class representation.
    """
    col_names = getattr(dataset, "column_names", None) or []
    if not label_column or label_column not in col_names:
        return dataset.select(range(min(max_samples, len(dataset))))

    labels = dataset[label_column]
    class_indices: dict[Any, list[int]] = {}
    for idx, label in enumerate(labels):
        class_indices.setdefault(label, []).append(idx)

    # Limit to num_classes if requested
    if num_classes and len(class_indices) > num_classes:
        rng = random.Random(42)
        chosen = rng.sample(sorted(class_indices.keys()), num_classes)
        class_indices = {k: class_indices[k] for k in chosen}

    n_classes = len(class_indices)
    per_class = max(1, max_samples // n_classes)

    selected: list[int] = []
    for cls_indices in class_indices.values():
        selected.extend(cls_indices[:per_class])

    selected = selected[:max_samples]
    return dataset.select(selected)


def _stratified_take(
    dataset: Any,
    max_samples: int,
    label_column: str | None,
    min_per_class: int | None = None,
    num_classes: int | None = None,
) -> list[dict[str, Any]]:
    """Take max_samples from a streaming dataset with class balance.

    Iterates through the streaming dataset collecting samples while
    enforcing a minimum per-class budget.  Because streaming datasets
    do not support random access we must iterate sequentially.

    The dataset is shuffled before scanning to avoid discovering only
    the first few classes from sorted streams.

    Args:
        dataset: An ``IterableDataset`` (streaming mode).
        max_samples: Target number of samples.
        label_column: Name of the label column.
        min_per_class: Minimum samples to collect per class before
            stopping.  ``None`` falls back to 1.
        num_classes: If set, limit to this many classes (randomly selected).

    Returns:
        List of example dicts.
    """
    if not label_column:
        return list(dataset.take(max_samples))

    min_pc = min_per_class or 1

    # Two-pass approach: first collect all available samples (up to a
    # generous scan limit), then do balanced subsampling.
    #
    # Scan limit: look at up to 20x max_samples (capped at 100k) when
    # min_per_class is requested, otherwise 10x (capped at 50k).
    if min_per_class and min_per_class > 1:
        scan_limit = min(max_samples * 20, 100_000)
    else:
        scan_limit = min(max_samples * 10, 50_000)

    # Shuffle to avoid only discovering early classes from sorted streams
    try:
        dataset = dataset.shuffle(seed=42, buffer_size=min(scan_limit, 50_000))
    except Exception:
        pass  # Fallback if shuffle is unsupported

    collected: list[dict[str, Any]] = []

    from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold cyan]Scanning dataset..."),
        BarColumn(),
        TextColumn("{task.completed}/{task.total} samples"),
        transient=True,
    )
    with progress:
        scan_task = progress.add_task("Scanning", total=scan_limit)
        for example in dataset:
            collected.append(example)
            progress.update(scan_task, advance=1)
            if len(collected) >= scan_limit:
                break

    # Group by class
    class_buckets: dict[Any, list[dict[str, Any]]] = {}
    for ex in collected:
        label = ex.get(label_column)
        class_buckets.setdefault(label, []).append(ex)

    # Limit to num_classes if requested
    if num_classes and len(class_buckets) > num_classes:
        rng = random.Random(42)
        chosen = rng.sample(sorted(class_buckets.keys()), num_classes)
        class_buckets = {k: class_buckets[k] for k in chosen}

    # Allocate samples proportionally with min_per_class guarantee
    n_classes = len(class_buckets)
    if n_classes == 0:
        return []

    per_class = max(min_pc, max_samples // n_classes)

    result: list[dict[str, Any]] = []
    for bucket in class_buckets.values():
        result.extend(bucket[:per_class])

    return result[:max_samples]


def _require_datasets() -> Any:
    """Lazy-import datasets library, raising helpful error if missing."""
    import importlib.util

    if importlib.util.find_spec("datasets") is None:
        raise BackendError(
            "The 'datasets' package is required for HuggingFace dataset loading. "
            "Install with: pip install datasets"
        )
    import datasets

    return datasets


def get_hf_dataset_info(dataset_name: str, subset: str | None = None) -> dict[str, Any]:
    """Get information about a HuggingFace dataset without downloading.

    Args:
        dataset_name: Name of the dataset on HuggingFace Hub (e.g., 'mnist').
        subset: Optional dataset subset/config name.

    Returns:
        Dict with dataset info including size estimates.

    Raises:
        NetworkError: If the dataset info cannot be retrieved.
    """
    datasets = _require_datasets()

    try:
        builder = datasets.load_dataset_builder(dataset_name, subset)
        info = builder.info

        # Extract size information
        size_bytes = 0
        if info.size_in_bytes:
            size_bytes = info.size_in_bytes
        elif info.splits:
            for split_name, split_info in info.splits.items():
                if hasattr(split_info, "num_bytes") and split_info.num_bytes:
                    size_bytes += split_info.num_bytes

        total_examples = 0
        if info.splits:
            for split_info in info.splits.values():
                if hasattr(split_info, "num_examples") and split_info.num_examples:
                    total_examples += split_info.num_examples

        num_classes = 0
        if info.features:
            for feat in info.features.values():
                if hasattr(feat, "num_classes") and feat.num_classes:
                    num_classes = feat.num_classes
                    break

        return {
            "name": dataset_name,
            "subset": subset,
            "description": info.description or "",
            "size_bytes": size_bytes,
            "splits": list(info.splits.keys()) if info.splits else [],
            "features": list(info.features.keys()) if info.features else [],
            "num_examples": total_examples,
            "num_classes": num_classes,
        }
    except Exception as exc:
        raise NetworkError(f"Failed to get dataset info for '{dataset_name}': {exc}") from exc


def check_hf_dataset_size(
    dataset_name: str,
    subset: str | None = None,
    threshold_bytes: int = DEFAULT_HF_SIZE_THRESHOLD_BYTES,
) -> tuple[int, bool]:
    """Check if a HuggingFace dataset exceeds the size threshold.

    Args:
        dataset_name: Name of the dataset on HuggingFace Hub.
        subset: Optional dataset subset/config name.
        threshold_bytes: Size threshold in bytes (default 1 GB).

    Returns:
        Tuple of (size_bytes, exceeds_threshold).
    """
    try:
        info = get_hf_dataset_info(dataset_name, subset)
        size_bytes = info.get("size_bytes", 0)
        return size_bytes, size_bytes > threshold_bytes
    except Exception:
        # If we can't get info, assume it might be large to be safe
        return 0, True


def extract_images_from_hf_dataset(
    dataset: Dataset,
    output_dir: Path,
    image_column: str = "image",
    label_column: str | None = None,
) -> tuple[list[Path], list[str | int]]:
    """Extract images from a HuggingFace dataset to disk.

    Args:
        dataset: HuggingFace dataset with image column.
        output_dir: Directory to save extracted images.
        image_column: Name of the column containing PIL Images.
        label_column: Optional name of the label column.

    Returns:
        Tuple of (list of image paths, list of labels).

    Raises:
        ConfigError: If the image column is not found.
    """
    Image = _require_pil()  # noqa: N806

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # column_names is not available on IterableDataset (streaming mode)
    if hasattr(dataset, "column_names") and dataset.column_names is not None:
        if image_column not in dataset.column_names:
            available = ", ".join(dataset.column_names)
            raise ConfigError(
                f"Image column '{image_column}' not found in dataset. "
                f"Available columns: {available}"
            )

    image_paths: list[Path] = []
    labels: list[str | int] = []

    for idx, example in enumerate(dataset):
        # Get image
        img_data = example[image_column]

        # Handle different image formats
        if hasattr(img_data, "save"):
            # PIL Image
            img = img_data
        elif isinstance(img_data, bytes):
            # Raw bytes - convert to PIL
            from io import BytesIO

            img = Image.open(BytesIO(img_data))
        else:
            logger.warning("Unsupported image format at index %d, skipping", idx)
            continue

        # Save image
        img_path = output_dir / f"image_{idx:08d}.jpg"
        if img.mode != "RGB":
            img = img.convert("RGB")
        img.save(img_path, "JPEG")
        image_paths.append(img_path)

        # Get label if available
        if label_column and label_column in example:
            labels.append(example[label_column])
        else:
            labels.append(0)  # Default label

    return image_paths, labels


def _split_vision_data(
    vision_data: dict[str, Any],
    val_fraction: float,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split vision data into train and validation sets with stratified sampling.

    Splits by class label to maintain class balance in both sets.

    Args:
        vision_data: Dict with "images", "annotations" (with "labels"), "classes".
        val_fraction: Fraction of data to use for validation (0-1).
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (train_data, val_data) dicts with same structure.
    """
    images = vision_data["images"]
    labels = vision_data.get("annotations", {}).get("labels", [])

    if not labels or len(labels) != len(images):
        # No labels or mismatch — do a simple random split
        rng = random.Random(seed)
        indices = list(range(len(images)))
        rng.shuffle(indices)
        val_count = max(1, int(len(images) * val_fraction))
        val_indices = set(indices[:val_count])
        train_images = [img for i, img in enumerate(images) if i not in val_indices]
        val_images = [img for i, img in enumerate(images) if i in val_indices]
        train_labels = (
            [lbl for i, lbl in enumerate(labels) if i not in val_indices] if labels else []
        )
        val_labels = [lbl for i, lbl in enumerate(labels) if i in val_indices] if labels else []
    else:
        # Stratified split by class
        rng = random.Random(seed)
        class_indices: dict[str, list[int]] = {}
        for idx, label in enumerate(labels):
            class_indices.setdefault(label, []).append(idx)

        train_indices: list[int] = []
        val_indices_list: list[int] = []
        for cls, indices in class_indices.items():
            rng.shuffle(indices)
            val_count = max(1, int(len(indices) * val_fraction))
            val_indices_list.extend(indices[:val_count])
            train_indices.extend(indices[val_count:])

        val_set = set(val_indices_list)
        train_images = [img for i, img in enumerate(images) if i not in val_set]
        val_images = [img for i, img in enumerate(images) if i in val_set]
        train_labels = [lbl for i, lbl in enumerate(labels) if i not in val_set]
        val_labels = [lbl for i, lbl in enumerate(labels) if i in val_set]

    train_data = {
        "images": train_images,
        "annotations": {"labels": train_labels},
        "classes": vision_data.get("classes", []),
    }
    val_data = {
        "images": val_images,
        "annotations": {"labels": val_labels},
        "classes": vision_data.get("classes", []),
    }
    return train_data, val_data


def load_hf_vision_dataset(
    dataset_name: str,
    subset: str | None = None,
    split: str = "train",
    image_column: str = "image",
    label_column: str | None = None,
    cache_dir: Path | str | None = None,
    max_samples: int | None = None,
    streaming: bool = False,
    output_dir: Path | str | None = None,
    min_per_class: int | None = None,
    num_classes: int | None = None,
    val_split: float | str | None = None,
    test_split: float | str | None = None,
    show_progress: bool = True,
    trust_remote_code: bool = False,
) -> dict[str, Any]:
    """Load a vision dataset from HuggingFace Hub.

    Downloads the dataset and extracts images to a directory on disk
    using ImageFolder structure (class subdirectories).  If ``output_dir``
    is provided the images are extracted there (persistent).  Otherwise a
    temporary directory is created (caller must clean up).

    When ``max_samples`` is set, stratified sampling is used to ensure
    proportional class representation instead of sequential selection.

    Args:
        dataset_name: Name of the dataset on HuggingFace Hub (e.g., 'mnist', 'cifar10').
        subset: Optional dataset subset/config name.
        split: Dataset split to load (default: 'train').
        image_column: Name of the column containing PIL Images.
        label_column: Optional name of the label column for labels.
        cache_dir: Optional cache directory for dataset files.
        max_samples: Optional limit on number of samples to load.
        streaming: If True, use streaming mode to avoid downloading the full dataset.
        output_dir: Optional persistent directory for extracted images.  When
            ``None`` a temporary directory is used instead.
        min_per_class: Minimum samples per class for balanced sampling
            (streaming mode only).
        num_classes: If set, limit to this many classes (randomly selected).
        val_split: Validation split — float fraction (0-1) to split from
            training data, or string name of an HF split to load separately.
        test_split: Test split — float fraction (0-1) to split from
            training data, or string name of an HF split to load separately.

    Returns:
        Dict with keys:
            - "images": list of image file paths
            - "annotations": format-specific annotation data (string labels)
            - "classes": list of class names (if available)
            - "format": VisionDataFormat.IMAGE_FOLDER
            - "temp_dir": Path to temp dir (only when output_dir is None)
            - "data_dir": Path to the extraction directory
            - "val_images": (optional) validation image paths
            - "val_annotations": (optional) validation annotation data
            - "test_images": (optional) test image paths
            - "test_annotations": (optional) test annotation data

    Raises:
        NetworkError: If the dataset download fails.
        ConfigError: If the dataset format is invalid.
        BackendError: If required dependencies are missing.
    """
    datasets = _require_datasets()

    # Check for HF token for gated datasets
    hf_token = os.environ.get("HF_TOKEN")

    logger.info("Loading vision dataset '%s' from HuggingFace Hub", dataset_name)

    try:
        kwargs: dict[str, Any] = {
            "split": split,
            "streaming": streaming,
            "trust_remote_code": trust_remote_code,
        }
        if cache_dir:
            kwargs["cache_dir"] = str(cache_dir)
        if hf_token:
            kwargs["token"] = hf_token

        dataset = datasets.load_dataset(dataset_name, subset, **kwargs)
    except Exception as exc:
        # Check for GatedRepoError directly (preferred), fall back to string matching
        is_gated = GatedRepoError is not None and isinstance(exc, GatedRepoError)
        if not is_gated:
            error_msg = str(exc)
            is_gated = "gated" in error_msg.lower() or "401" in error_msg or "403" in error_msg
        if is_gated:
            raise NetworkError(
                f"Access denied for dataset '{dataset_name}'. This may be a gated dataset.\n"
                "Set the HF_TOKEN environment variable with a valid HuggingFace token:\n"
                "  export HF_TOKEN=hf_..."
            ) from exc
        raise NetworkError(f"Failed to load dataset '{dataset_name}': {exc}") from exc

    # Capture features BEFORE .take() — IterableDataset.take() loses features
    original_features = getattr(dataset, "features", None)

    # Resolve class names from features FIRST (before sampling may discard info)
    classes: list[str] = []
    effective_label_col = label_column or "label"
    if original_features and effective_label_col in original_features:
        feature = original_features[effective_label_col]
        if hasattr(feature, "names"):
            classes = list(feature.names)

    # Limit samples with stratified sampling if requested
    if max_samples:
        if streaming:
            logger.info("Limiting streaming dataset to %d samples (stratified)", max_samples)
            dataset = _stratified_take(
                dataset,
                max_samples,
                effective_label_col,
                min_per_class,
                num_classes=num_classes,
            )
        elif hasattr(dataset, "__len__") and len(dataset) > max_samples:
            logger.info("Limiting dataset to %d samples (stratified)", max_samples)
            dataset = _stratified_select(
                dataset,
                max_samples,
                effective_label_col,
                num_classes=num_classes,
            )

    # Determine extraction directory
    is_temp = False
    if output_dir:
        extract_dir = Path(output_dir)
        extract_dir.mkdir(parents=True, exist_ok=True)
    else:
        extract_dir = Path(tempfile.mkdtemp(prefix="forgeml_hf_vision_"))
        is_temp = True

    try:
        # Extract images to disk in ImageFolder structure with class names
        _, image_paths, labels = extract_hf_vision_to_disk(
            dataset,
            extract_dir,
            image_column,
            label_column=effective_label_col,
            class_names=classes or None,
            show_progress=show_progress,
        )

        # Filter classes to only those actually present in extracted data
        if labels:
            actual_classes = sorted(set(labels))
            if actual_classes and not (len(actual_classes) == 1 and actual_classes[0] == "images"):
                if classes and len(actual_classes) < len(classes):
                    logger.warning(
                        "Sampled data contains %d of %d classes from dataset metadata. "
                        "Increase max_samples or scan_limit for better class coverage.",
                        len(actual_classes),
                        len(classes),
                    )
                classes = list(actual_classes)

        logger.info(
            "Extracted %d images from HF dataset '%s' to %s",
            len(image_paths),
            dataset_name,
            extract_dir,
        )

        result: dict[str, Any] = {
            "images": image_paths,
            "annotations": {"labels": labels},
            "classes": classes,
            "format": VisionDataFormat.IMAGE_FOLDER,
            "temp_dir": extract_dir if is_temp else None,
            "data_dir": extract_dir,
            "source": f"hf:{dataset_name}",
        }

        # Handle val_split
        if val_split is not None:
            if isinstance(val_split, str):
                # Load a separate HF split for validation
                logger.info("Loading validation split '%s' from HF dataset", val_split)
                val_result = load_hf_vision_dataset(
                    dataset_name=dataset_name,
                    subset=subset,
                    split=val_split,
                    image_column=image_column,
                    label_column=label_column,
                    cache_dir=cache_dir,
                    max_samples=max_samples,
                    streaming=streaming,
                    output_dir=Path(str(extract_dir) + "_val") if extract_dir else None,
                    min_per_class=min_per_class,
                    num_classes=num_classes,
                    show_progress=show_progress,
                    trust_remote_code=trust_remote_code,
                )
                result["val_images"] = val_result["images"]
                result["val_annotations"] = val_result["annotations"]
            elif isinstance(val_split, (int, float)):
                # Split from training data
                train_data, val_data = _split_vision_data(result, float(val_split))
                result["images"] = train_data["images"]
                result["annotations"] = train_data["annotations"]
                result["val_images"] = val_data["images"]
                result["val_annotations"] = val_data["annotations"]
                logger.info(
                    "Split: %d train, %d validation images",
                    len(result["images"]),
                    len(result["val_images"]),
                )

        # Handle test_split
        if test_split is not None:
            if isinstance(test_split, str):
                # Load a separate HF split for testing
                logger.info("Loading test split '%s' from HF dataset", test_split)
                test_result = load_hf_vision_dataset(
                    dataset_name=dataset_name,
                    subset=subset,
                    split=test_split,
                    image_column=image_column,
                    label_column=label_column,
                    cache_dir=cache_dir,
                    max_samples=max_samples,
                    streaming=streaming,
                    output_dir=Path(str(extract_dir) + "_test") if extract_dir else None,
                    min_per_class=min_per_class,
                    num_classes=num_classes,
                    show_progress=show_progress,
                    trust_remote_code=trust_remote_code,
                )
                result["test_images"] = test_result["images"]
                result["test_annotations"] = test_result["annotations"]
            elif isinstance(test_split, (int, float)):
                # Split from current training data (after val split)
                current_data = {
                    "images": result["images"],
                    "annotations": result["annotations"],
                    "classes": result["classes"],
                }
                train_data, test_data = _split_vision_data(current_data, float(test_split))
                result["images"] = train_data["images"]
                result["annotations"] = train_data["annotations"]
                result["test_images"] = test_data["images"]
                result["test_annotations"] = test_data["annotations"]
                logger.info(
                    "Split: %d train, %d test images",
                    len(result["images"]),
                    len(result["test_images"]),
                )

        return result

    except Exception:
        # Clean up on failure — only remove temp dirs automatically
        if is_temp and extract_dir.exists():
            shutil.rmtree(extract_dir)
        raise


class VisionDataFormat(str, enum.Enum):
    """Supported vision data formats."""

    IMAGE_FOLDER = "image_folder"
    COCO = "coco"
    YOLO = "yolo"


@dataclass
class ImageStats:
    """Statistics from image integrity validation."""

    total_images: int = 0
    valid_images: int = 0
    corrupt_images: int = 0
    format_distribution: dict[str, int] = field(default_factory=dict)
    resolutions: list[tuple[int, int]] = field(default_factory=list)
    min_resolution: tuple[int, int] | None = None
    max_resolution: tuple[int, int] | None = None
    avg_width: float = 0.0
    avg_height: float = 0.0
    corrupt_files: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".tif", ".webp"}


def _require_pil() -> Any:
    """Lazy-import PIL, raising a helpful error if missing."""
    import importlib.util

    if importlib.util.find_spec("PIL") is None:
        raise BackendError(
            "Pillow is required for vision data loading. Install with: pip install Pillow"
        )
    from PIL import Image

    return Image


def _find_images(directory: Path) -> list[Path]:
    """Recursively find all image files in a directory.

    Args:
        directory: Root directory to search.

    Returns:
        Sorted list of image file paths.
    """
    images = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS:
            images.append(path)
    return images


class VisionValidator:
    """Validate vision datasets by checking image integrity."""

    def validate_vision_dataset(
        self,
        image_paths: list[Path],
        show_progress: bool = True,
    ) -> ImageStats:
        """Verify image integrity and collect dataset statistics.

        Uses PIL.Image.verify() to check each image before training.
        Reports total images, valid/corrupt counts, format distribution,
        and resolution statistics.

        Args:
            image_paths: List of image file paths to validate.
            show_progress: Whether to display a Rich progress bar.

        Returns:
            ImageStats with validation results and statistics.
        """
        Image = _require_pil()  # noqa: N806

        stats = ImageStats(total_images=len(image_paths))

        if not image_paths:
            stats.warnings.append("No images found in dataset.")
            return stats

        widths: list[int] = []
        heights: list[int] = []

        iterator: Any = image_paths
        if show_progress:
            try:
                from rich.progress import Progress

                progress = Progress()
                progress.start()
                task = progress.add_task("Validating images...", total=len(image_paths))
                iterator = image_paths
                _use_progress = True
            except ImportError:
                _use_progress = False
        else:
            _use_progress = False

        try:
            for img_path in iterator:
                try:
                    with Image.open(img_path) as img:
                        # Get info before verify (verify can close internal data)
                        fmt = img.format or "UNKNOWN"
                        width, height = img.size

                        # Verify image integrity
                        img.verify()

                    stats.valid_images += 1

                    # Track format distribution
                    fmt_key = fmt.upper()
                    stats.format_distribution[fmt_key] = (
                        stats.format_distribution.get(fmt_key, 0) + 1
                    )

                    # Track resolutions
                    stats.resolutions.append((width, height))
                    widths.append(width)
                    heights.append(height)

                except Exception as exc:
                    stats.corrupt_images += 1
                    stats.corrupt_files.append(str(img_path))
                    logger.warning("Corrupt image: %s — %s", img_path, exc)

                if _use_progress:
                    progress.update(task, advance=1)  # type: ignore[possibly-undefined]
        finally:
            if _use_progress:
                progress.stop()  # type: ignore[possibly-undefined]

        # Compute resolution stats
        if widths:
            stats.avg_width = sum(widths) / len(widths)
            stats.avg_height = sum(heights) / len(heights)
            stats.min_resolution = (min(widths), min(heights))
            stats.max_resolution = (max(widths), max(heights))

        # Add warnings
        if stats.corrupt_images > 0:
            pct = stats.corrupt_images / stats.total_images * 100
            stats.warnings.append(
                f"Found {stats.corrupt_images} corrupt images ({pct:.1f}% of dataset)."
            )

        if stats.total_images < 10:
            stats.warnings.append(
                f"Very small dataset ({stats.total_images} images). "
                "Consider using more data for better results."
            )

        for warning in stats.warnings:
            logger.warning(warning)

        return stats


class VisionLoader:
    """Load vision datasets in various formats."""

    def __init__(self) -> None:
        self._validator = VisionValidator()
        self._temp_dir: Path | None = None

    def load_vision_data(
        self,
        path: str | Path | None = None,
        fmt: VisionDataFormat | str = VisionDataFormat.IMAGE_FOLDER,
        validate: bool = True,
        show_progress: bool = True,
        source_type: str = "path",
        dataset_name: str | None = None,
        dataset_subset: str | None = None,
        split: str = "train",
        size_threshold_bytes: int = DEFAULT_HF_SIZE_THRESHOLD_BYTES,
        yes: bool = False,
        confirm_callback: Any | None = None,
        streaming: bool = False,
        max_samples: int | None = None,
        output_dir: Path | str | None = None,
        min_per_class: int | None = None,
        num_classes: int | None = None,
        val_split: float | str | None = None,
        test_split: float | str | None = None,
        trust_remote_code: bool = False,
    ) -> dict[str, Any]:
        """Load a vision dataset from disk or HuggingFace Hub.

        Args:
            path: Path to dataset root directory or annotation file (for local datasets).
            fmt: Vision data format (image_folder, coco, yolo).
            validate: Whether to run image integrity validation.
            show_progress: Whether to show progress bars during validation.
            source_type: "path" for local, "hf" for HuggingFace Hub dataset.
            dataset_name: HF Hub dataset name (e.g., "org/dataset"). Required if source_type="hf".
            dataset_subset: Optional subset/config name for HF dataset.
            split: Dataset split to load (default: "train").
            size_threshold_bytes: Size threshold for prompting approval (default: 1GB).
            yes: If True, skip confirmation prompt for large downloads.
            confirm_callback: Optional callback function(size_str) -> bool for confirmation.
            streaming: If True, use streaming mode for HF datasets.
            max_samples: Optional limit on number of samples to load.
            output_dir: Optional persistent directory for HF image extraction.
            min_per_class: Minimum samples per class for balanced sampling.
            num_classes: If set, limit to this many classes.
            val_split: Validation split — float fraction or HF split name.
            test_split: Test split — float fraction or HF split name.

        Returns:
            Dict with keys:
                - "images": list of image file paths
                - "annotations": format-specific annotation data
                - "classes": list of class names (if applicable)
                - "stats": ImageStats (if validate=True)
                - "format": the VisionDataFormat used
                - "source_type": the source type used
                - "dataset_name": HF dataset name (if source_type="hf")

        Raises:
            ConfigError: If the path doesn't exist or format is invalid.
            BackendError: If required dependencies are missing.
        """
        if isinstance(fmt, str):
            try:
                fmt = VisionDataFormat(fmt)
            except ValueError:
                valid = ", ".join(f.value for f in VisionDataFormat)
                raise ConfigError(f"Unknown vision format '{fmt}'. Valid formats: {valid}")

        if source_type == "hf":
            if not dataset_name:
                raise ConfigError("dataset_name is required when source_type='hf'")
            result = self._load_hf_dataset(
                dataset_name=dataset_name,
                subset=dataset_subset,
                split=split,
                fmt=fmt,
                size_threshold_bytes=size_threshold_bytes,
                yes=yes,
                confirm_callback=confirm_callback,
                streaming=streaming,
                max_samples=max_samples,
                output_dir=output_dir,
                min_per_class=min_per_class,
                num_classes=num_classes,
                val_split=val_split,
                test_split=test_split,
                show_progress=show_progress,
                trust_remote_code=trust_remote_code,
            )
        elif source_type == "path":
            if not path:
                raise ConfigError("path is required when source_type='path'")
            path = Path(path)
            if not path.exists():
                raise ConfigError(f"Vision dataset path does not exist: {path}")

            if fmt == VisionDataFormat.IMAGE_FOLDER:
                result = self._load_image_folder(path)
            elif fmt == VisionDataFormat.COCO:
                result = self._load_coco(path)
            elif fmt == VisionDataFormat.YOLO:
                result = self._load_yolo(path)
            else:
                raise ConfigError(f"Unsupported vision format: {fmt}")
        else:
            raise ConfigError(f"Unknown source_type: {source_type}. Use 'path' or 'hf'.")

        result["format"] = fmt
        result["source_type"] = source_type

        if source_type == "hf" and dataset_name:
            result["dataset_name"] = dataset_name

        if validate:
            all_images = list(result["images"])
            if result.get("val_images"):
                all_images.extend(result["val_images"])
            if result.get("test_images"):
                all_images.extend(result["test_images"])
            stats = self._validator.validate_vision_dataset(all_images, show_progress=show_progress)
            result["stats"] = stats

        return result

    def _load_hf_dataset(
        self,
        dataset_name: str,
        subset: str | None,
        split: str,
        fmt: VisionDataFormat,
        size_threshold_bytes: int,
        yes: bool,
        confirm_callback: Any | None,
        streaming: bool = False,
        max_samples: int | None = None,
        output_dir: Path | str | None = None,
        min_per_class: int | None = None,
        num_classes: int | None = None,
        val_split: float | str | None = None,
        test_split: float | str | None = None,
        show_progress: bool = True,
        trust_remote_code: bool = False,
    ) -> dict[str, Any]:
        """Load a vision dataset from HuggingFace Hub and extract to disk.

        Args:
            dataset_name: HF Hub dataset name.
            subset: Optional subset/config name.
            split: Dataset split.
            fmt: Target format for extraction (only IMAGE_FOLDER supported).
            size_threshold_bytes: Size threshold for prompting approval.
            yes: Skip confirmation if True.
            confirm_callback: Optional confirmation callback.
            streaming: If True, use streaming mode to avoid full download.
            max_samples: Optional limit on number of samples to load.
            output_dir: Optional persistent directory for extracted images.
            min_per_class: Minimum samples per class for balanced sampling.
            num_classes: If set, limit to this many classes.
            val_split: Validation split — float fraction or HF split name.
            test_split: Test split — float fraction or HF split name.

        Returns:
            Dict with images, annotations, and classes.
        """
        # Check dataset size and prompt for approval if needed
        dataset_size = estimate_dataset_size(dataset_name, subset)

        if dataset_size and dataset_size > size_threshold_bytes and not yes:
            size_str = format_size(dataset_size)
            logger.warning(
                "Dataset '%s' is approximately %s. "
                "Large downloads may take significant time and bandwidth.",
                dataset_name,
                size_str,
            )

            if confirm_callback:
                proceed = confirm_callback(size_str)
                if not proceed:
                    raise ConfigError(f"Download cancelled by user for dataset: {dataset_name}")

        # Load from HF Hub — pass label_column so labels are extracted correctly
        result = load_hf_vision_dataset(
            dataset_name=dataset_name,
            subset=subset,
            split=split,
            label_column="label",
            cache_dir=None,
            max_samples=max_samples,
            streaming=streaming,
            output_dir=output_dir,
            min_per_class=min_per_class,
            num_classes=num_classes,
            val_split=val_split,
            test_split=test_split,
            show_progress=show_progress,
            trust_remote_code=trust_remote_code,
        )

        # Only track temp dirs for cleanup
        if result.get("temp_dir"):
            self._temp_dir = result["temp_dir"]

        return result

    def cleanup(self) -> None:
        """Clean up temporary directories created during HF dataset loading."""
        if self._temp_dir and self._temp_dir.exists():
            try:
                shutil.rmtree(self._temp_dir)
                logger.debug("Cleaned up temp directory: %s", self._temp_dir)
            except Exception as exc:
                logger.warning("Failed to cleanup temp directory %s: %s", self._temp_dir, exc)
            self._temp_dir = None

    def _load_image_folder(self, root: Path) -> dict[str, Any]:
        """Load an ImageFolder dataset (directory with class subdirectories).

        Expected structure:
            root/
                class_a/
                    img1.jpg
                    img2.jpg
                class_b/
                    img3.jpg

        Args:
            root: Root directory of the ImageFolder dataset.

        Returns:
            Dict with images, annotations (labels), and classes.
        """
        if not root.is_dir():
            raise ConfigError(f"ImageFolder format requires a directory, got: {root}")

        images: list[Path] = []
        labels: list[str] = []
        classes: list[str] = []

        # Each subdirectory is a class
        subdirs = sorted([d for d in root.iterdir() if d.is_dir()])

        if not subdirs:
            # Flat directory — images without class labels (e.g., generation)
            images = _find_images(root)
            logger.info(
                "Loaded flat ImageFolder with %d images (no class labels)",
                len(images),
            )
            return {
                "images": images,
                "annotations": {"labels": []},
                "classes": [],
            }

        for subdir in subdirs:
            class_name = subdir.name
            classes.append(class_name)
            class_images = _find_images(subdir)
            for img in class_images:
                images.append(img)
                labels.append(class_name)

        logger.info(
            "Loaded ImageFolder with %d images across %d classes",
            len(images),
            len(classes),
        )

        return {
            "images": images,
            "annotations": {"labels": labels},
            "classes": classes,
        }

    def _load_coco(self, path: Path) -> dict[str, Any]:
        """Load a COCO JSON annotation dataset.

        Expected structure:
            path is the annotation JSON file.
            Images are referenced by relative paths within the JSON.

        Args:
            path: Path to the COCO annotation JSON file or directory
                  containing annotations/*.json and images/.

        Returns:
            Dict with images, annotations, and classes.
        """
        # Determine annotation file and image root
        if path.is_file() and path.suffix == ".json":
            annotation_file = path
            image_root = path.parent / "images"
            if not image_root.exists():
                image_root = path.parent
        elif path.is_dir():
            # Look for standard COCO structure
            ann_dir = path / "annotations"
            if ann_dir.exists():
                json_files = sorted(ann_dir.glob("*.json"))
                if not json_files:
                    raise ConfigError(f"No JSON annotation files in {ann_dir}")
                annotation_file = json_files[0]
            else:
                json_files = sorted(path.glob("*.json"))
                if not json_files:
                    raise ConfigError(f"No JSON annotation files found in {path}")
                annotation_file = json_files[0]
            image_root = path / "images"
            if not image_root.exists():
                image_root = path
        else:
            raise ConfigError(f"COCO format requires a JSON file or directory, got: {path}")

        try:
            with open(annotation_file, encoding="utf-8") as f:
                coco_data = json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            raise ConfigError(
                f"Failed to read COCO annotation file '{annotation_file}': {exc}"
            ) from exc

        # Extract image paths
        coco_images = coco_data.get("images", [])
        images: list[Path] = []
        id_to_path: dict[int, Path] = {}

        for img_info in coco_images:
            file_name = img_info.get("file_name", "")
            img_path = image_root / file_name
            if img_path.exists():
                images.append(img_path)
                id_to_path[img_info["id"]] = img_path
            else:
                logger.warning("Image not found: %s", img_path)

        # Extract categories
        categories = coco_data.get("categories", [])
        classes = [cat.get("name", str(cat.get("id"))) for cat in categories]

        # Keep raw annotations for downstream use
        annotations = coco_data.get("annotations", [])

        logger.info(
            "Loaded COCO dataset with %d images, %d annotations, %d classes",
            len(images),
            len(annotations),
            len(classes),
        )

        return {
            "images": images,
            "annotations": {
                "raw": annotations,
                "id_to_path": id_to_path,
                "categories": categories,
            },
            "classes": classes,
        }

    def _load_yolo(self, path: Path) -> dict[str, Any]:
        """Load a YOLO txt annotation dataset.

        Expected structure:
            path/
                images/
                    img1.jpg
                labels/
                    img1.txt    (each line: class_id cx cy w h)
                data.yaml       (optional: class names)

        Args:
            path: Root directory of the YOLO dataset.

        Returns:
            Dict with images, annotations, and classes.
        """
        if not path.is_dir():
            raise ConfigError(f"YOLO format requires a directory, got: {path}")

        # Find images directory
        images_dir = path / "images"
        if not images_dir.exists():
            # Try using root directly
            images_dir = path

        labels_dir = path / "labels"

        images = _find_images(images_dir)

        # Parse labels
        annotations: list[dict[str, Any]] = []
        for img_path in images:
            label_path = labels_dir / (img_path.stem + ".txt")
            img_annotations: list[dict[str, Any]] = []

            if label_path.exists():
                try:
                    with open(label_path, encoding="utf-8") as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) >= 5:
                                img_annotations.append(
                                    {
                                        "class_id": int(parts[0]),
                                        "cx": float(parts[1]),
                                        "cy": float(parts[2]),
                                        "w": float(parts[3]),
                                        "h": float(parts[4]),
                                    }
                                )
                except (ValueError, OSError) as exc:
                    logger.warning("Failed to parse label file %s: %s", label_path, exc)

            annotations.append(
                {
                    "image": str(img_path),
                    "boxes": img_annotations,
                }
            )

        # Try to load class names from data.yaml
        classes: list[str] = []
        data_yaml = path / "data.yaml"
        if data_yaml.exists():
            try:
                import yaml

                with open(data_yaml, encoding="utf-8") as f:
                    data_config = yaml.safe_load(f)
                if isinstance(data_config, dict) and "names" in data_config:
                    names = data_config["names"]
                    if isinstance(names, list):
                        classes = [str(n) for n in names]
                    elif isinstance(names, dict):
                        classes = [str(names[k]) for k in sorted(names.keys())]
            except Exception as exc:
                logger.warning("Failed to parse data.yaml: %s", exc)

        logger.info(
            "Loaded YOLO dataset with %d images, %d classes",
            len(images),
            len(classes),
        )

        return {
            "images": images,
            "annotations": {"boxes": annotations},
            "classes": classes,
        }
