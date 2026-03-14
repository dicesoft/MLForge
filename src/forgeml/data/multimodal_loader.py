"""Multimodal data loading for VLM (Vision-Language Model) datasets.

Handles LLaVA-style JSON conversation formats with image references.
Heavy dependencies (PIL, datasets) are lazy-imported.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from forgeml.exceptions import ConfigError

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


def _convert_hf_messages(messages: list[dict]) -> list[dict[str, str]]:
    """Convert HF chat format (role/content) to LLaVA format (from/value)."""
    result = []
    role_map = {"user": "human", "assistant": "gpt", "system": "system"}
    for msg in messages:
        role = role_map.get(msg.get("role", ""), msg.get("role", ""))
        content = msg.get("content", "")
        # content can be string or list of content items
        if isinstance(content, list):
            text_parts = [
                item.get("text", "")
                for item in content
                if isinstance(item, dict) and item.get("type") == "text" and item.get("text")
            ]
            content = " ".join(text_parts)
        if content:
            result.append({"from": role, "value": str(content)})
    return result


@dataclass
class MultimodalStats:
    """Statistics about a loaded multimodal dataset."""

    total_samples: int = 0
    valid_samples: int = 0
    missing_images: int = 0
    total_conversations: int = 0
    avg_turns_per_conversation: float = 0.0
    missing_image_paths: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class MultimodalLoader:
    """Loader for multimodal VLM datasets.

    Supports LLaVA-style JSON format with image+text conversation pairs.
    """

    def load_multimodal_data(
        self,
        *,
        path: str | None = None,
        dataset_name: str | None = None,
        dataset_subset: str | None = None,
        split: str = "train",
        image_dir: str | None = None,
        max_samples: int | None = None,
        validate_images: bool = True,
        trust_remote_code: bool = False,
    ) -> dict[str, Any]:
        """Load a multimodal dataset from local path or HuggingFace Hub.

        Args:
            path: Path to local JSON file with conversations.
            dataset_name: HuggingFace Hub dataset name.
            dataset_subset: HuggingFace dataset subset/config.
            split: Dataset split to load.
            image_dir: Base directory for resolving image paths.
            max_samples: Maximum number of samples to load.
            validate_images: Whether to check that image files exist.

        Returns:
            Dict with keys:
                - "conversations": list of conversation dicts
                - "image_paths": list of resolved image paths
                - "stats": MultimodalStats object

        Raises:
            ConfigError: If neither path nor dataset_name is provided.
        """
        if path:
            return self._load_local(
                path=path,
                image_dir=image_dir,
                max_samples=max_samples,
                validate_images=validate_images,
            )
        elif dataset_name:
            return self._load_hf(
                dataset_name=dataset_name,
                dataset_subset=dataset_subset,
                split=split,
                max_samples=max_samples,
                trust_remote_code=trust_remote_code,
            )
        else:
            raise ConfigError(
                "Multimodal dataset configuration must specify either 'path' (local) "
                "or 'name' (HuggingFace Hub)."
            )

    def _load_local(
        self,
        *,
        path: str,
        image_dir: str | None,
        max_samples: int | None,
        validate_images: bool,
    ) -> dict[str, Any]:
        """Load multimodal data from a local JSON file or directory."""
        json_path = Path(path)
        if not json_path.exists():
            raise ConfigError(f"Multimodal data file not found: {json_path}")

        # Handle directory: glob for *.json files inside
        if json_path.is_dir():
            json_files = sorted(json_path.glob("*.json"))
            if len(json_files) == 0:
                raise ConfigError(
                    f"No JSON files found in directory: {json_path}\n"
                    "Expected a LLaVA-style JSON file with format:\n"
                    '  [{"image": "img.jpg", "conversations": '
                    '[{"from": "human", "value": "..."}, '
                    '{"from": "gpt", "value": "..."}]}]'
                )
            elif len(json_files) == 1:
                json_path = json_files[0]
                logger.info("Using JSON file: %s", json_path)
            else:
                file_list = "\n  ".join(str(f.name) for f in json_files)
                raise ConfigError(
                    f"Multiple JSON files found in directory: {json_path}\n"
                    f"  {file_list}\n"
                    "Please specify the exact file path in your config."
                )

        try:
            with open(json_path, encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"Invalid JSON in multimodal data file {json_path}: {exc}") from exc

        # ------------------------------------------------------------------
        # Normalize dict-wrapper JSON formats (e.g. {"data": [...]})
        # ------------------------------------------------------------------
        array_keys = ("data", "samples", "annotations", "images")

        if isinstance(data, dict):
            # Case 1: dict with a recognizable array key
            for key in array_keys:
                if key in data and isinstance(data[key], list):
                    logger.warning(
                        "JSON is a dict wrapper with key '%s'; extracting the array.", key
                    )
                    data = data[key]
                    break
            else:
                # Case 2: single-sample dict (has 'image' or 'conversations')
                if "image" in data or "conversations" in data:
                    logger.warning("JSON is a single sample dict; wrapping in a list.")
                    data = [data]
                else:
                    # Case 3: unrecognized dict
                    actual = ", ".join(sorted(data.keys()))
                    expected = ", ".join(array_keys)
                    raise ConfigError(
                        f"Multimodal data: got dict with keys [{actual}] — "
                        f"expected a JSON array or a dict with one of [{expected}]"
                    )
        elif not isinstance(data, list):
            raise ConfigError(f"Multimodal data must be a JSON array, got {type(data).__name__}")

        # Resolve image directory
        base_dir = Path(image_dir) if image_dir else json_path.parent

        stats = MultimodalStats(total_samples=len(data))
        conversations: list[dict[str, Any]] = []
        image_paths: list[str] = []

        for i, sample in enumerate(data):
            if max_samples and len(conversations) >= max_samples:
                break

            if not isinstance(sample, dict):
                logger.warning("Sample %d is not a dict, skipping.", i)
                continue

            # Extract image path
            img_ref = sample.get("image", "")
            if img_ref:
                img_path = base_dir / img_ref
                if validate_images and not img_path.exists():
                    stats.missing_images += 1
                    stats.missing_image_paths.append(str(img_path))
                    logger.warning("Missing image: %s", img_path)
                    continue
                image_paths.append(str(img_path))
            else:
                image_paths.append("")

            # Extract conversations
            convos = sample.get("conversations", [])
            if not convos:
                logger.warning("Sample %d has no conversations, skipping.", i)
                continue

            stats.total_conversations += len(convos)
            conversations.append(sample)
            stats.valid_samples += 1

        if not conversations:
            raise ConfigError(
                "No valid multimodal samples found. "
                f"Total: {stats.total_samples}, "
                f"missing images: {stats.missing_images}"
            )

        stats.avg_turns_per_conversation = (
            stats.total_conversations / stats.valid_samples if stats.valid_samples > 0 else 0.0
        )

        if stats.missing_images > 0:
            stats.warnings.append(f"{stats.missing_images} samples skipped due to missing images.")

        return {
            "conversations": conversations,
            "image_paths": image_paths,
            "stats": stats,
        }

    def _load_hf(
        self,
        *,
        dataset_name: str,
        dataset_subset: str | None,
        split: str,
        max_samples: int | None,
        trust_remote_code: bool = False,
    ) -> dict[str, Any]:
        """Load multimodal data from HuggingFace Hub."""
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ConfigError(
                f"Missing required package: {exc}. Install with: pip install datasets"
            ) from exc

        try:
            ds_kwargs: dict[str, Any] = {
                "path": dataset_name,
                "split": split,
                "trust_remote_code": trust_remote_code,
            }
            if dataset_subset:
                ds_kwargs["name"] = dataset_subset
            dataset = load_dataset(**ds_kwargs)
        except Exception as exc:
            raise ConfigError(f"Failed to load HF dataset '{dataset_name}': {exc}") from exc

        stats = MultimodalStats()
        conversations: list[dict[str, Any]] = []
        image_paths: list[str] = []

        for i, sample in enumerate(dataset):
            if max_samples and len(conversations) >= max_samples:
                break
            stats.total_samples += 1

            # Build conversation dict from HF sample
            conv_sample: dict[str, Any] = {}

            # Handle image column (could be PIL image or path)
            img = sample.get("image")
            if img is None:
                # HF VSFT format uses "images" (list)
                images_list = sample.get("images", [])
                if images_list:
                    img = images_list[0]  # Use first image
            if img is not None:
                # For HF datasets, image is usually a PIL Image
                # Store as-is; the backend will handle conversion
                conv_sample["image"] = img
                image_paths.append(f"hf://{dataset_name}/{i}")
            else:
                image_paths.append("")

            # Handle conversations
            convos = sample.get("conversations", [])
            if convos:
                conv_sample["conversations"] = convos
                stats.total_conversations += len(convos)
            else:
                # Try HF chat format: "messages" with role/content structure
                messages = sample.get("messages", [])
                if messages:
                    converted = _convert_hf_messages(messages)
                    if converted:
                        conv_sample["conversations"] = converted
                        stats.total_conversations += len(converted)
                    else:
                        continue
                else:
                    # Existing fallback: question/answer or text/chosen
                    question = sample.get("question", sample.get("text", ""))
                    answer = sample.get("answer", sample.get("chosen", ""))
                    if question or answer:
                        conv_sample["conversations"] = [
                            {"from": "human", "value": str(question)},
                            {"from": "gpt", "value": str(answer)},
                        ]
                        stats.total_conversations += 2
                    else:
                        continue

            conversations.append(conv_sample)
            stats.valid_samples += 1

        if not conversations:
            raise ConfigError(f"No valid multimodal samples from '{dataset_name}'.")

        stats.avg_turns_per_conversation = (
            stats.total_conversations / stats.valid_samples if stats.valid_samples > 0 else 0.0
        )

        return {
            "conversations": conversations,
            "image_paths": image_paths,
            "stats": stats,
        }
