"""forge predict vision — vision classification inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer

from forgeml.cli._error_handler import handle_errors
from forgeml.cli._predict_utils import (
    _IMAGE_EXTENSIONS,
    PredictionKind,
    collect_images,
    output_csv,
    output_json,
    output_table,
    resolve_model_path,
    save_to_file,
    suppress_tqdm,
)
from forgeml.cli.console import console, error, info, success, warning


@handle_errors
def predict_vision(
    input_path: str = typer.Argument(
        ...,
        help="Path to an image file or directory of images.",
    ),
    model: str | None = typer.Option(  # noqa: UP007
        None,
        "--model",
        "-m",
        help="Path to trained model directory (with config.json).",
    ),
    top_k: int = typer.Option(
        5,
        "--top-k",
        "-k",
        help="Number of top predictions to show.",
    ),
    output_format: str = typer.Option(
        "table",
        "--format",
        "-f",
        help="Output format: table, json, or csv.",
    ),
    config: str | None = typer.Option(  # noqa: UP007
        None,
        "--config",
        "-c",
        help="Path to forge config YAML to auto-detect model from output.dir.",
    ),
    output: str | None = typer.Option(  # noqa: UP007
        None,
        "--output",
        "-o",
        help="Save predictions to file (supported: .json, .jsonl, .csv, .txt).",
    ),
) -> None:
    """Run vision model inference on images.

    Loads a trained classification model and predicts labels for input images.
    The model can be specified directly with --model, or auto-detected from
    a forge config file's output.dir.
    """
    input_p = Path(input_path)
    if not input_p.exists():
        error(f"Input path does not exist: {input_path}")
        raise typer.Exit(code=1)

    # Collect images
    images = collect_images(input_p)
    if not images:
        error(
            f"No image files found at: {input_path}\n"
            f"Supported formats: {', '.join(sorted(_IMAGE_EXTENSIONS))}"
        )
        raise typer.Exit(code=1)

    # Resolve model path
    model_path = resolve_model_path(model, config)
    if model_path is None:
        error(
            "No model path specified. Use --model <path> or --config <forge.yaml> "
            "to auto-detect from output directory."
        )
        raise typer.Exit(code=1)

    if not Path(model_path).exists():
        error(f"Model path does not exist: {model_path}")
        raise typer.Exit(code=1)

    # Check for config.json
    config_file = Path(model_path) / "config.json"
    if not config_file.exists():
        error(
            f"No config.json found in {model_path}. "
            "Ensure this is a valid HuggingFace model directory."
        )
        raise typer.Exit(code=1)

    # Load model
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification
    except ImportError as exc:
        error(f"Missing required package: {exc}. Install with: pip install torch transformers")
        raise typer.Exit(code=1) from None

    with console.status("[bold cyan]Loading model..."), suppress_tqdm():
        try:
            processor = AutoImageProcessor.from_pretrained(model_path)
            model_obj = AutoModelForImageClassification.from_pretrained(model_path)
            model_obj.eval()
        except Exception as exc:
            error(f"Failed to load model: {exc}")
            raise typer.Exit(code=1) from None

    info(f"Model loaded: {model_path}")
    info(f"Labels: {len(model_obj.config.id2label)} classes")
    info(f"Images: {len(images)}")
    console.print()

    # Run inference
    all_predictions: list[dict[str, Any]] = []

    try:
        from PIL import Image
    except ImportError:
        error("Pillow is required for image processing. Install with: pip install Pillow")
        raise typer.Exit(code=1) from None

    with console.status("[bold cyan]Running inference..."):
        for img_path in images:
            try:
                img = Image.open(img_path).convert("RGB")
                inputs = processor(img, return_tensors="pt")

                with torch.no_grad():
                    outputs = model_obj(**inputs)
                    logits = outputs.logits
                    probs = torch.nn.functional.softmax(logits, dim=-1)
                    top_probs, top_indices = torch.topk(probs[0], min(top_k, probs.shape[-1]))

                predictions = []
                for prob, idx in zip(top_probs, top_indices):
                    label = model_obj.config.id2label.get(idx.item(), f"class_{idx.item()}")
                    predictions.append(
                        {
                            "label": label,
                            "confidence": prob.item(),
                        }
                    )

                all_predictions.append(
                    {
                        "image": str(img_path),
                        "predictions": predictions,
                    }
                )
            except Exception as exc:
                warning(f"Failed to process {img_path.name}: {exc}")
                all_predictions.append(
                    {
                        "image": str(img_path),
                        "predictions": [],
                        "error": str(exc),
                    }
                )

    # Display results
    if output_format == "json":
        output_json(all_predictions)
    elif output_format == "csv":
        output_csv(all_predictions)
    else:
        output_table(all_predictions)

    if output:
        save_to_file(all_predictions, output, PredictionKind.VISION_CLASSIFICATION)

    success(f"Processed {len(images)} image(s).")
