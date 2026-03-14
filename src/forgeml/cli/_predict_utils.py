"""Shared utilities for predict subcommands."""

from __future__ import annotations

import csv
import json
import os
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from typing import Any

import typer

from forgeml.cli.console import console, error, success

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tiff", ".tif"}

_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a"}

_OUTPUT_EXTENSIONS = {".json": "json", ".jsonl": "jsonl", ".csv": "csv", ".txt": "text"}


class PredictionKind(Enum):
    VISION_CLASSIFICATION = "vision_classification"
    AUDIO_CLASSIFICATION = "audio_classification"
    AUDIO_ASR = "audio_asr"
    ML_CLASSIFICATION = "ml_classification"
    ML_TIMESERIES = "ml_timeseries"
    MULTIMODAL = "multimodal"
    LLM = "llm"


@contextmanager
def suppress_tqdm():
    """Temporarily disable tqdm progress bars."""
    prev = os.environ.get("TQDM_DISABLE")
    os.environ["TQDM_DISABLE"] = "1"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("TQDM_DISABLE", None)
        else:
            os.environ["TQDM_DISABLE"] = prev


def collect_images(input_path: Path) -> list[Path]:
    """Collect image files from a path (single file or directory)."""
    if input_path.is_file():
        if input_path.suffix.lower() in _IMAGE_EXTENSIONS:
            return [input_path]
        return []

    if input_path.is_dir():
        images = []
        for f in sorted(input_path.rglob("*")):
            if f.is_file() and f.suffix.lower() in _IMAGE_EXTENSIONS:
                images.append(f)
        return images

    return []


def collect_audio_files(input_path: Path) -> list[Path]:
    """Collect audio files from a path (single file or directory)."""
    if input_path.is_file():
        if input_path.suffix.lower() in _AUDIO_EXTENSIONS:
            return [input_path]
        return []

    if input_path.is_dir():
        files = []
        for f in sorted(input_path.rglob("*")):
            if f.is_file() and f.suffix.lower() in _AUDIO_EXTENSIONS:
                files.append(f)
        return files

    return []


def resolve_model_path(model: str | None, config_path: str | None) -> str | None:
    """Resolve model path from --model flag or config file."""
    if model:
        return model

    if config_path:
        try:
            import yaml

            config_p = Path(config_path)
            if config_p.exists():
                data = yaml.safe_load(config_p.read_text(encoding="utf-8"))
                output_dir = data.get("output", {}).get("dir")
                if output_dir:
                    from forgeml.cli._helpers import find_latest_model_dir

                    latest = find_latest_model_dir(Path(output_dir))
                    if latest:
                        return str(latest)
        except Exception:
            pass

    # Try default config
    from forgeml.constants import DEFAULT_CONFIG

    default_config = Path(DEFAULT_CONFIG)
    if default_config.exists():
        try:
            import yaml

            data = yaml.safe_load(default_config.read_text(encoding="utf-8"))
            output_dir = data.get("output", {}).get("dir")
            if output_dir:
                from forgeml.cli._helpers import find_latest_model_dir

                latest = find_latest_model_dir(Path(output_dir))
                if latest:
                    return str(latest)
        except Exception:
            pass

    return None


# ---------------------------------------------------------------------------
# Display formatters
# ---------------------------------------------------------------------------


def output_table(predictions: list[dict[str, Any]], source_key: str = "image") -> None:
    """Display predictions as a Rich table."""
    from rich.table import Table

    for pred in predictions:
        image_name = Path(pred[source_key]).name

        if pred.get("error"):
            console.print(f"[red]Error processing {image_name}: {pred['error']}[/red]")
            continue

        table = Table(
            title=f"[bold]{image_name}[/bold]",
            show_header=True,
            header_style="bold",
            pad_edge=False,
        )
        table.add_column("#", style="dim", width=3)
        table.add_column("Label", style="bold")
        table.add_column("Confidence", justify="right")
        table.add_column("", width=20)  # Visual bar

        for rank, p in enumerate(pred["predictions"], 1):
            confidence = p["confidence"]
            pct = f"{confidence:.1%}"
            bar_width = int(confidence * 20)
            bar = "\u2588" * bar_width + "\u2591" * (20 - bar_width)

            if confidence >= 0.5:
                style = "green"
            elif confidence >= 0.1:
                style = "yellow"
            else:
                style = "dim"

            table.add_row(
                str(rank),
                p["label"],
                f"[{style}]{pct}[/{style}]",
                f"[{style}]{bar}[/{style}]",
            )

        console.print(table)
        console.print()


def output_json(predictions: list[dict[str, Any]]) -> None:
    """Output predictions as JSON."""
    console.print(json.dumps(predictions, indent=2))


def output_csv(predictions: list[dict[str, Any]], source_key: str = "image") -> None:
    """Output predictions as CSV."""
    console.print(f"{source_key},rank,label,confidence")
    for pred in predictions:
        if pred.get("error"):
            continue
        for rank, p in enumerate(pred["predictions"], 1):
            source_name = Path(pred[source_key]).name
            console.print(f"{source_name},{rank},{p['label']},{p['confidence']:.6f}")


# ---------------------------------------------------------------------------
# File output helpers (--output / -o)
# ---------------------------------------------------------------------------


def _report_file_saved(output_path: str, count: int, label: str) -> None:
    """Print a success message after saving predictions to a file."""
    success(f"Saved {count} {label} to {output_path}")


def _write_json(items: list[dict[str, Any]], path: Path) -> None:
    """Write items as pretty-printed JSON."""
    path.write_text(json.dumps(items, indent=2, default=str), encoding="utf-8")


def _write_jsonl(items: list[dict[str, Any]], path: Path) -> None:
    """Write items as JSON Lines (one JSON object per line)."""
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, default=str) + "\n")


def _write_csv(
    items: list[dict[str, Any]], path: Path, kind: PredictionKind, source_key: str
) -> None:
    """Write items as CSV with columns appropriate to the prediction kind."""
    f = path.open("w", encoding="utf-8", newline="")
    writer = csv.writer(f)

    if kind == PredictionKind.VISION_CLASSIFICATION:
        writer.writerow(["source", "predicted_class", "confidence"])
        for item in items:
            source = Path(item.get(source_key, "")).name
            if item.get("error"):
                writer.writerow([source, "ERROR", item["error"]])
                continue
            for p in item.get("predictions", []):
                writer.writerow([source, p["label"], f"{p['confidence']:.6f}"])

    elif kind == PredictionKind.AUDIO_CLASSIFICATION:
        writer.writerow(["source", "predicted_class", "confidence"])
        for item in items:
            source = Path(item.get(source_key, "")).name
            if item.get("error"):
                writer.writerow([source, "ERROR", item["error"]])
                continue
            for p in item.get("predictions", []):
                writer.writerow([source, p["label"], f"{p['confidence']:.6f}"])

    elif kind == PredictionKind.AUDIO_ASR:
        writer.writerow(["source", "transcription"])
        for item in items:
            source = Path(item.get(source_key, "")).name
            writer.writerow([source, item.get("transcription", "")])

    elif kind == PredictionKind.ML_CLASSIFICATION:
        has_prob = items and "probability" in items[0]
        header = ["row", "predicted"]
        if has_prob:
            header.append("probability")
        writer.writerow(header)
        for item in items:
            row = [item["row"], item["predicted"]]
            if has_prob:
                row.append(f"{item['probability']:.4f}")
            writer.writerow(row)

    elif kind == PredictionKind.ML_TIMESERIES:
        writer.writerow(["ds", "yhat", "yhat_lower", "yhat_upper"])
        for item in items:
            lower = item.get("yhat_lower")
            upper = item.get("yhat_upper")
            writer.writerow(
                [
                    item["ds"],
                    f"{item['yhat']:.4f}",
                    f"{lower:.4f}" if lower is not None else "",
                    f"{upper:.4f}" if upper is not None else "",
                ]
            )

    elif kind == PredictionKind.MULTIMODAL:
        writer.writerow(["source", "prompt", "response"])
        for item in items:
            writer.writerow(
                [
                    item.get("image", ""),
                    item.get("prompt", ""),
                    item.get("generated_text", ""),
                ]
            )

    elif kind == PredictionKind.LLM:
        writer.writerow(["prompt", "response"])
        for item in items:
            writer.writerow([item.get("prompt", ""), item.get("generated_text", "")])

    f.close()


def _write_text(
    items: list[dict[str, Any]], path: Path, kind: PredictionKind, source_key: str
) -> None:
    """Write items as human-readable plain text."""
    lines: list[str] = []

    if kind == PredictionKind.VISION_CLASSIFICATION:
        for item in items:
            source = Path(item.get(source_key, "")).name
            lines.append(f"=== {source} ===")
            if item.get("error"):
                lines.append(f"  ERROR: {item['error']}")
            else:
                for rank, p in enumerate(item.get("predictions", []), 1):
                    lines.append(f"  {rank}. {p['label']} ({p['confidence']:.1%})")
            lines.append("")

    elif kind == PredictionKind.AUDIO_CLASSIFICATION:
        for item in items:
            source = Path(item.get(source_key, "")).name
            lines.append(f"=== {source} ===")
            if item.get("error"):
                lines.append(f"  ERROR: {item['error']}")
            else:
                for rank, p in enumerate(item.get("predictions", []), 1):
                    lines.append(f"  {rank}. {p['label']} ({p['confidence']:.1%})")
            lines.append("")

    elif kind == PredictionKind.AUDIO_ASR:
        for item in items:
            source = Path(item.get(source_key, "")).name
            lines.append(f"[{source}]")
            lines.append(item.get("transcription", ""))
            lines.append("")

    elif kind == PredictionKind.ML_CLASSIFICATION:
        for item in items:
            prob_str = f" (prob={item['probability']:.4f})" if "probability" in item else ""
            lines.append(f"Row {item['row']}: {item['predicted']}{prob_str}")

    elif kind == PredictionKind.ML_TIMESERIES:
        for item in items:
            lower = item.get("yhat_lower")
            upper = item.get("yhat_upper")
            bounds = ""
            if lower is not None and upper is not None:
                bounds = f"  [{lower:.4f}, {upper:.4f}]"
            lines.append(f"{item['ds']}: {item['yhat']:.4f}{bounds}")

    elif kind == PredictionKind.MULTIMODAL:
        for item in items:
            lines.append(f"Image: {item.get('image', '')}")
            lines.append(f"Prompt: {item.get('prompt', '')}")
            lines.append(f"Response: {item.get('generated_text', '')}")
            lines.append("")

    elif kind == PredictionKind.LLM:
        for item in items:
            lines.append(f"Prompt: {item.get('prompt', '')}")
            lines.append(f"Response: {item.get('generated_text', '')}")
            lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def save_to_file(
    data: dict[str, Any] | list[dict[str, Any]],
    output_path: str,
    kind: PredictionKind,
    source_key: str = "image",
) -> None:
    """Save prediction data to a file, inferring format from the extension."""
    path = Path(output_path)
    ext = path.suffix.lower()

    if ext not in _OUTPUT_EXTENSIONS:
        supported = ", ".join(sorted(_OUTPUT_EXTENSIONS.keys()))
        error(f"Unsupported output format '{ext}'. Supported extensions: {supported}")
        raise typer.Exit(code=1)

    fmt = _OUTPUT_EXTENSIONS[ext]

    # Normalise to list
    items: list[dict[str, Any]] = data if isinstance(data, list) else [data]

    # Ensure parent directory exists
    path.parent.mkdir(parents=True, exist_ok=True)

    if fmt == "json":
        _write_json(items, path)
    elif fmt == "jsonl":
        _write_jsonl(items, path)
    elif fmt == "csv":
        _write_csv(items, path, kind, source_key)
    elif fmt == "text":
        _write_text(items, path, kind, source_key)

    _report_file_saved(output_path, len(items), kind.value.replace("_", " ") + " prediction(s)")
