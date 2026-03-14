"""Model card generation for HuggingFace Hub publishing."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Per-modality "How to Use" snippets
# ---------------------------------------------------------------------------

_USAGE_SNIPPETS: dict[str, str] = {
    "text": """\
```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("{repo_id}")
tokenizer = AutoTokenizer.from_pretrained("{repo_id}")

inputs = tokenizer("Hello, world!", return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=128)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```""",
    "vision": """\
```python
from transformers import AutoModelForImageClassification, AutoFeatureExtractor
from PIL import Image

model = AutoModelForImageClassification.from_pretrained("{repo_id}")
extractor = AutoFeatureExtractor.from_pretrained("{repo_id}")

image = Image.open("image.jpg")
inputs = extractor(images=image, return_tensors="pt")
outputs = model(**inputs)
predicted_class = outputs.logits.argmax(-1).item()
```""",
    "audio": """\
```python
from transformers import pipeline

pipe = pipeline("automatic-speech-recognition", model="{repo_id}")
result = pipe("audio.wav")
print(result["text"])
```""",
    "multimodal": """\
```python
from transformers import AutoProcessor, AutoModelForVision2Seq
from PIL import Image

model = AutoModelForVision2Seq.from_pretrained("{repo_id}")
processor = AutoProcessor.from_pretrained("{repo_id}")

image = Image.open("image.jpg")
inputs = processor(images=image, text="Describe this image.", return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=256)
print(processor.decode(outputs[0], skip_special_tokens=True))
```""",
    "tabular": """\
```python
import joblib

model = joblib.load("{repo_id}/model.joblib")
predictions = model.predict(X_test)
```""",
}

_DEFAULT_USAGE = """\
```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("{repo_id}")
tokenizer = AutoTokenizer.from_pretrained("{repo_id}")
```"""

# ---------------------------------------------------------------------------
# Per-modality extra training detail rows
# ---------------------------------------------------------------------------


def _get_modality_training_rows(config: Any) -> list[tuple[str, str]]:
    """Return extra training detail rows specific to the modality.

    Args:
        config: ForgeConfig instance.

    Returns:
        List of (label, value) tuples for extra table rows.
    """
    task_type = config.task.type
    modality = task_type.split("/")[0] if "/" in task_type else ""
    rows: list[tuple[str, str]] = []

    if modality == "audio" and hasattr(config, "audio") and config.audio is not None:
        rows.append(("Sample Rate", str(config.audio.sample_rate)))
        if config.audio.language:
            rows.append(("Language", config.audio.language))

    if modality == "vision":
        if config.training.image_size:
            rows.append(("Image Size", str(config.training.image_size)))

    if modality == "tabular" and hasattr(config, "tabular") and config.tabular is not None:
        rows.append(("Algorithm", config.tabular.algorithm))
        rows.append(("Problem Type", config.tabular.problem_type))

    if modality == "multimodal" and hasattr(config, "multimodal") and config.multimodal is not None:
        rows.append(("Image Size", str(config.multimodal.image_size)))
        if config.multimodal.freeze_vision_tower:
            rows.append(("Vision Tower", "frozen"))

    # Seq2seq tasks: show max_target_length
    if config.training.max_target_length is not None:
        rows.append(("Max Target Length", str(config.training.max_target_length)))

    return rows


# ---------------------------------------------------------------------------
# Base template
# ---------------------------------------------------------------------------

_MODEL_CARD_TEMPLATE = """\
---
{yaml_front_matter}---

# {model_name}

This model was trained using [ForgeML](https://github.com/forgeml/forgeml).

## Training Details

| Setting | Value |
|---------|-------|
| Task | {task_type} |
| Base Model | {base_model} |
| Backend | {backend} |
| Epochs | {epochs} |
| Batch Size | {batch_size} |
| Learning Rate | {learning_rate} |
| Max Seq Length | {max_seq_length} |
| LoRA Rank | {lora_rank} |
| Quantization | {quantization} |
{extra_training_rows}
## Dataset

| Setting | Value |
|---------|-------|
| Path | {dataset_path} |
| Format | {dataset_format} |
| Split | {dataset_split} |

{metrics_section}
{hardware_section}
## How to Use

{usage_snippet}

## License

{license}
"""


def _format_yaml_front_matter(
    task_type: str,
    base_model: str,
    license_id: str,
    dataset_name: str | None = None,
) -> str:
    """Build YAML front matter for the model card.

    Args:
        task_type: The training task type (e.g. text/chat).
        base_model: Name of the base model.
        license_id: License identifier.
        dataset_name: Optional dataset name.

    Returns:
        YAML front matter string.
    """
    lines = [
        f"base_model: {base_model}",
        f"license: {license_id}",
        "library_name: transformers",
        f"tags:\n  - forgeml\n  - {task_type.replace('/', '-')}",
    ]
    if dataset_name:
        lines.append(f"datasets:\n  - {dataset_name}")
    return "\n".join(lines) + "\n"


def _format_metrics_section(metrics: dict[str, Any]) -> str:
    """Format training metrics into a markdown section.

    Args:
        metrics: Dictionary of metric names to values.

    Returns:
        Markdown table string, or empty string if no metrics.
    """
    if not metrics:
        return ""

    lines = ["## Training Metrics", "", "| Metric | Value |", "|--------|-------|"]
    for key, value in metrics.items():
        if isinstance(value, float):
            lines.append(f"| {key} | {value:.4f} |")
        else:
            lines.append(f"| {key} | {value} |")
    return "\n".join(lines) + "\n\n"


def _format_hardware_section(hardware_info: dict[str, Any] | None) -> str:
    """Format hardware info into a markdown section.

    Args:
        hardware_info: Dictionary with hardware details.

    Returns:
        Markdown section string, or empty string if no info.
    """
    if not hardware_info:
        return ""

    lines = ["## Hardware", ""]
    if "gpu" in hardware_info:
        lines.append(f"- **GPU**: {hardware_info['gpu']}")
    if "vram_mb" in hardware_info:
        lines.append(f"- **VRAM**: {hardware_info['vram_mb']:,} MB")
    if "cpu" in hardware_info:
        lines.append(f"- **CPU**: {hardware_info['cpu']}")
    if "ram_mb" in hardware_info:
        lines.append(f"- **RAM**: {hardware_info['ram_mb']:,} MB")
    if "duration_seconds" in hardware_info:
        minutes = hardware_info["duration_seconds"] / 60
        lines.append(f"- **Training Time**: {minutes:.1f} minutes")
    return "\n".join(lines) + "\n\n"


def _get_usage_snippet(task_type: str, repo_id: str) -> str:
    """Get the per-modality usage snippet.

    Args:
        task_type: Task type string (e.g. "text/chat").
        repo_id: Repository ID for template substitution.

    Returns:
        Formatted code snippet string.
    """
    modality = task_type.split("/")[0] if "/" in task_type else ""
    template = _USAGE_SNIPPETS.get(modality, _DEFAULT_USAGE)
    return template.format(repo_id=repo_id)


def detect_hardware_info() -> dict[str, Any]:
    """Auto-detect current hardware and return a dict for model card generation.

    Returns:
        Dict with keys like 'gpu', 'vram_mb', 'cpu', 'ram_mb'.
        Empty dict if detection fails.
    """
    info: dict[str, Any] = {}
    try:
        from forgeml.hardware.detection import detect_hardware

        hw = detect_hardware()
        info["cpu"] = hw.cpu_name
        info["ram_mb"] = hw.ram_total_mb
        if hw.gpus:
            gpu = hw.gpus[0]
            info["gpu"] = gpu.name
            info["vram_mb"] = gpu.vram_total_mb
    except Exception:
        logger.debug("Hardware detection failed for model card", exc_info=True)
    return info


def generate_model_card(
    config: Any,
    repo_id: str = "",
    metrics: dict[str, Any] | None = None,
    hardware_info: dict[str, Any] | None = None,
    license_id: str = "apache-2.0",
) -> str:
    """Generate a model card README.md with YAML front matter.

    Supports per-modality usage snippets and extra training detail rows
    for all modalities (text, vision, audio, multimodal, tabular).

    Args:
        config: ForgeConfig instance with training configuration.
        repo_id: The HuggingFace repository ID.
        metrics: Optional dictionary of training metrics.
        hardware_info: Optional dictionary with hardware details.
        license_id: License identifier for the model card.

    Returns:
        The model card content as a string.
    """
    base_model = config.model.name
    task_type = config.task.type
    dataset_name = config.dataset.name or config.dataset.path

    yaml_fm = _format_yaml_front_matter(
        task_type=task_type,
        base_model=base_model,
        license_id=license_id,
        dataset_name=dataset_name,
    )

    metrics_section = _format_metrics_section(metrics or {})
    hardware_section = _format_hardware_section(hardware_info)

    model_name = repo_id.split("/")[-1] if "/" in repo_id else (repo_id or base_model)
    effective_repo_id = repo_id or base_model

    # Per-modality usage snippet
    usage_snippet = _get_usage_snippet(task_type, effective_repo_id)

    # Extra modality-specific training rows
    extra_rows = _get_modality_training_rows(config)
    extra_training_rows = ""
    if extra_rows:
        extra_training_rows = (
            "\n".join(f"| {label} | {value} |" for label, value in extra_rows) + "\n"
        )

    card = _MODEL_CARD_TEMPLATE.format(
        yaml_front_matter=yaml_fm,
        model_name=model_name,
        task_type=task_type,
        base_model=base_model,
        backend=config.backend,
        epochs=config.training.epochs,
        batch_size=config.training.batch_size,
        learning_rate=config.training.learning_rate,
        max_seq_length=config.training.max_seq_length,
        lora_rank=config.lora.rank if hasattr(config, "lora") else "N/A",
        quantization=config.model.quantization or "none",
        dataset_path=config.dataset.path or config.dataset.name or "N/A",
        dataset_format=config.dataset.format or "auto",
        dataset_split=config.dataset.split,
        metrics_section=metrics_section,
        hardware_section=hardware_section,
        repo_id=effective_repo_id,
        license=license_id,
        usage_snippet=usage_snippet,
        extra_training_rows=extra_training_rows,
    )

    return card


def generate_model_card_from_result(
    config: Any,
    train_result: Any,
    repo_id: str = "",
    license_id: str = "apache-2.0",
    auto_hardware: bool = True,
) -> str:
    """Generate a model card from a ForgeConfig and TrainResult.

    Convenience wrapper that auto-extracts metrics and hardware info.

    Args:
        config: ForgeConfig instance.
        train_result: TrainResult from a completed training run.
        repo_id: The HuggingFace repository ID.
        license_id: License identifier.
        auto_hardware: Whether to auto-detect hardware info.

    Returns:
        The model card content as a string.
    """
    metrics = dict(train_result.metrics) if train_result.metrics else {}
    if train_result.baseline_metrics:
        for k, v in train_result.baseline_metrics.items():
            metrics[f"baseline_{k}"] = v

    hardware_info: dict[str, Any] = {}
    if auto_hardware:
        hardware_info = detect_hardware_info()
    if train_result.duration_seconds:
        hardware_info["duration_seconds"] = train_result.duration_seconds

    return generate_model_card(
        config=config,
        repo_id=repo_id,
        metrics=metrics,
        hardware_info=hardware_info,
        license_id=license_id,
    )


def write_model_card(
    output_dir: str | Path,
    config: Any,
    repo_id: str = "",
    metrics: dict[str, Any] | None = None,
    hardware_info: dict[str, Any] | None = None,
    license_id: str = "apache-2.0",
) -> Path:
    """Generate and write a model card to a directory.

    Args:
        output_dir: Directory to write the README.md to.
        config: ForgeConfig instance.
        repo_id: The HuggingFace repository ID.
        metrics: Optional training metrics.
        hardware_info: Optional hardware details.
        license_id: License identifier.

    Returns:
        Path to the written README.md file.
    """
    output_dir = Path(output_dir)
    content = generate_model_card(
        config=config,
        repo_id=repo_id,
        metrics=metrics,
        hardware_info=hardware_info,
        license_id=license_id,
    )

    readme_path = output_dir / "README.md"
    readme_path.write_text(content, encoding="utf-8")
    logger.info("Model card written to: %s", readme_path)
    return readme_path
