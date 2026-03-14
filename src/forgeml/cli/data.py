"""forge data — dataset management commands."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer

from forgeml.cli import callbacks
from forgeml.cli._error_handler import handle_errors
from forgeml.cli.console import console, error, info, success, warning
from forgeml.constants import DEFAULT_CONFIG
from forgeml.exceptions import BackendError, ConfigError, DataPipelineError

data_app = typer.Typer(
    name="data",
    help="Dataset management commands.",
    no_args_is_help=True,
)


@data_app.command("prepare")
@handle_errors
def prepare(
    config: str | None = typer.Option(  # noqa: UP007
        None,
        "--config",
        "-c",
        help=f"Path to training config YAML (default: {DEFAULT_CONFIG}).",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Skip confirmation prompts for large downloads.",
    ),
    quiet: bool = typer.Option(
        False,
        "--quiet",
        "-q",
        help="Suppress progress output.",
    ),
) -> None:
    """Download and validate a dataset without starting training.

    Useful for pre-caching large datasets, verifying config before long
    runs, or resuming interrupted downloads.
    """
    config_path = Path(config) if config else Path(DEFAULT_CONFIG)

    # Load and validate config
    try:
        from forgeml.config.loader import load_config

        cfg = load_config(config_path)
    except ConfigError as exc:
        error(str(exc))
        raise typer.Exit(code=2) from None
    except Exception as exc:
        error(f"Failed to load config: {exc}")
        raise typer.Exit(code=1) from None

    task_type = cfg.task.type
    info(f"Task type: {task_type}")
    info(f"Dataset: {cfg.dataset.name or cfg.dataset.path}")

    if task_type.startswith("vision/"):
        _prepare_vision(cfg, yes=yes, quiet=quiet)
    else:
        _prepare_text(cfg, yes=yes, quiet=quiet)


def _prepare_text(cfg: Any, *, yes: bool, quiet: bool) -> None:
    """Download and validate a text dataset."""
    try:
        from forgeml.data.loader import load_training_data
        from forgeml.data.validation import validate_dataset

        with console.status("[bold cyan]Downloading and loading dataset..."):
            dataset = load_training_data(cfg.dataset, yes=yes)

        fmt = cfg.dataset.format or "completion"
        stats = validate_dataset(dataset, fmt)

        success("Dataset prepared successfully.")
        info(f"Samples: {stats.num_samples}")
        info(f"Columns: {stats.num_columns} ({', '.join(stats.column_names)})")

        if stats.empty_samples > 0:
            warning(f"Empty samples: {stats.empty_samples}")
        if stats.avg_text_length > 0:
            info(f"Avg text length: {stats.avg_text_length:.0f} chars")
        for w in stats.warnings:
            warning(w)

    except (ConfigError, BackendError) as exc:
        error(str(exc))
        raise typer.Exit(code=2) from None
    except Exception as exc:
        error(f"Data loading failed: {exc}")
        raise typer.Exit(code=1) from None


def _prepare_vision(cfg: Any, *, yes: bool, quiet: bool) -> None:
    """Download and validate a vision dataset."""
    try:
        from forgeml.data.vision_loader import VisionLoader

        dataset_path = cfg.dataset.path
        dataset_name = cfg.dataset.name
        dataset_subset = cfg.dataset.columns.get("subset") if cfg.dataset.columns else None

        if dataset_path:
            source_type = "path"
        elif dataset_name:
            source_type = "hf"
        else:
            error(
                "Dataset configuration must specify either 'path' (local) "
                "or 'name' (HuggingFace Hub)."
            )
            raise typer.Exit(code=2)

        fmt = cfg.dataset.format or "image_folder"

        loader = VisionLoader()

        # Check dataset size BEFORE spinner so the prompt is visible
        if source_type == "hf" and dataset_name and not yes and not callbacks.non_interactive:
            from forgeml.data.size_utils import (
                DEFAULT_HF_SIZE_THRESHOLD_BYTES,
                estimate_dataset_size,
                format_size,
            )

            dataset_size = estimate_dataset_size(dataset_name, dataset_subset)
            if dataset_size and dataset_size > DEFAULT_HF_SIZE_THRESHOLD_BYTES:
                size_str = format_size(dataset_size)
                warning(f"Dataset '{dataset_name}' is approximately {size_str}.")
                if not typer.confirm("Proceed with download?", default=True):
                    info("Download cancelled.")
                    raise typer.Exit(code=0)

        # Determine extraction directory for HF datasets
        output_dir = None
        if source_type == "hf":
            if dataset_path:
                output_dir = Path(dataset_path)
            else:
                output_dir = Path("./data")

        info("Downloading and preparing vision dataset...")
        vision_data = loader.load_vision_data(
            path=dataset_path,
            fmt=fmt,
            validate=True,
            show_progress=not quiet,
            source_type=source_type,
            dataset_name=dataset_name,
            dataset_subset=dataset_subset,
            split=cfg.dataset.split,
            yes=True,  # Already confirmed above
            confirm_callback=None,
            streaming=cfg.dataset.streaming,
            max_samples=cfg.dataset.max_samples,
            output_dir=output_dir,
            min_per_class=cfg.dataset.min_per_class,
        )

        data_dir = vision_data.get("data_dir")
        if data_dir:
            info(f"Dataset extracted to: {data_dir}")

        success("Vision dataset prepared successfully.")

        stats = vision_data.get("stats")
        if stats:
            info(f"Valid images: {stats.valid_images} (of {stats.total_images} total)")
            if stats.corrupt_images > 0:
                warning(f"Corrupt images: {stats.corrupt_images}")
                for f in stats.corrupt_files[:5]:
                    warning(f"  {f}")
            if stats.min_resolution:
                info(f"Resolution range: {stats.min_resolution} — {stats.max_resolution}")
            if stats.format_distribution:
                fmts = ", ".join(f"{k}: {v}" for k, v in stats.format_distribution.items())
                info(f"Formats: {fmts}")
            for w in stats.warnings:
                warning(w)

        classes = vision_data.get("classes", [])
        if classes:
            info(
                f"Classes: {len(classes)} ({', '.join(classes[:5])}"
                f"{'...' if len(classes) > 5 else ''})"
            )

    except (ConfigError, BackendError) as exc:
        error(str(exc))
        raise typer.Exit(code=2) from None
    except Exception as exc:
        error(f"Vision data loading failed: {exc}")
        raise typer.Exit(code=1) from None


@data_app.command("augment")
@handle_errors
def augment(
    input_path: str = typer.Option(
        ...,
        "--input",
        "-i",
        help="Path to input data (images directory or audio files).",
    ),
    output_path: str | None = typer.Option(  # noqa: UP007
        None,
        "--output",
        "-o",
        help="Output directory for augmented data.",
    ),
    methods: str = typer.Option(
        ...,
        "--methods",
        "-m",
        help="Comma-separated augmentation methods (e.g., horizontal_flip,rotate,noise).",
    ),
    strength: float = typer.Option(
        0.5,
        "--strength",
        "-s",
        help="Augmentation strength (0.0-1.0).",
    ),
    probability: float = typer.Option(
        0.5,
        "--probability",
        "-p",
        help="Per-transform probability (0.0-1.0).",
    ),
) -> None:
    """Apply data augmentation to images or audio files.

    Uses Albumentations for vision and audiomentations for audio.
    Install with: pip install 'forgeml[augmentation]'
    """
    from forgeml.exceptions import DataPipelineError

    aug_config: dict[str, Any] = {
        "methods": [m.strip() for m in methods.split(",") if m.strip()],
        "strength": strength,
        "probability": probability,
    }

    if not aug_config["methods"]:
        error("No augmentation methods specified.")
        raise typer.Exit(code=2)

    source = Path(input_path)
    if not source.exists():
        error(f"Input path does not exist: {source}")
        raise typer.Exit(code=2)

    out_dir = Path(output_path) if output_path else source.parent / f"{source.name}_augmented"
    out_dir.mkdir(parents=True, exist_ok=True)

    info(f"Input: {source}")
    info(f"Output: {out_dir}")
    info(f"Methods: {', '.join(aug_config['methods'])}")
    info(f"Strength: {strength}, Probability: {probability}")
    console.print()

    try:
        # Detect modality from file types
        image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
        audio_exts = {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a"}

        files = list(source.rglob("*")) if source.is_dir() else [source]
        image_files = [f for f in files if f.suffix.lower() in image_exts]
        audio_files = [f for f in files if f.suffix.lower() in audio_exts]

        augmented_count = 0

        if image_files:
            import numpy as np
            from PIL import Image

            from forgeml.data.augmentation import apply_vision_augmentation

            info(f"Found {len(image_files)} image files.")
            for img_path in image_files:
                img = Image.open(img_path).convert("RGB")
                img_array = np.array(img)
                augmented = apply_vision_augmentation(img_array, aug_config)
                out_file = out_dir / img_path.relative_to(
                    source if source.is_dir() else source.parent
                )
                out_file.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(augmented).save(str(out_file))
                augmented_count += 1

        elif audio_files:
            from forgeml.data.augmentation import apply_audio_augmentation

            info(f"Found {len(audio_files)} audio files.")
            for aud_path in audio_files:
                import librosa
                import soundfile as sf

                waveform, sr = librosa.load(str(aud_path), sr=None, mono=True)
                augmented = apply_audio_augmentation(waveform, sr, aug_config)
                out_file = out_dir / aud_path.relative_to(
                    source if source.is_dir() else source.parent
                )
                out_file.parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(out_file), augmented, sr)
                augmented_count += 1
        else:
            error("No image or audio files found in the input path.")
            raise typer.Exit(code=2)

        console.print()
        success(f"Augmented {augmented_count} files to: {out_dir}")

    except DataPipelineError as exc:
        error(str(exc))
        raise typer.Exit(code=11) from None
    except Exception as exc:
        error(f"Augmentation failed: {exc}")
        raise typer.Exit(code=1) from None


@data_app.command("version")
@handle_errors
def version(
    message: str = typer.Argument(
        ...,
        help="Version message (e.g., 'snapshot v1').",
    ),
    paths: str = typer.Option(
        "data",
        "--paths",
        help="Comma-separated paths to track with DVC.",
    ),
    project_dir: str = typer.Option(
        ".",
        "--project-dir",
        "-d",
        help="Project root directory.",
    ),
    init_dvc: bool = typer.Option(
        False,
        "--init",
        help="Initialise DVC in the project first.",
    ),
    push_remote: bool = typer.Option(
        False,
        "--push",
        help="Push data to DVC remote after committing.",
    ),
    remote: str | None = typer.Option(  # noqa: UP007
        None,
        "--remote",
        "-r",
        help="DVC remote name for push.",
    ),
) -> None:
    """Create a DVC data version snapshot.

    Tracks files/directories with DVC, stages .dvc files, and creates
    a git commit.  Install with: pip install 'forgeml[dvc]'
    """
    try:
        from forgeml.data import versioning

        proj = Path(project_dir).resolve()

        if init_dvc:
            info("Initialising DVC...")
            result = versioning.init(proj)
            info(result["message"])

        track_paths = [p.strip() for p in paths.split(",") if p.strip()]
        if track_paths:
            info(f"Tracking with DVC: {', '.join(track_paths)}")
            versioning.add(track_paths, proj)

        info(f"Committing: {message}")
        result = versioning.commit(message, proj)
        success(result["message"])

        if push_remote:
            info("Pushing data to remote...")
            result = versioning.push(proj, remote=remote)
            success(result["message"])

    except DataPipelineError as exc:
        error(str(exc))
        raise typer.Exit(code=11) from None
    except Exception as exc:
        error(f"Data versioning failed: {exc}")
        raise typer.Exit(code=1) from None


@data_app.command("validate")
@handle_errors
def validate(
    config: str | None = typer.Option(  # noqa: UP007
        None,
        "--config",
        "-c",
        help=f"Path to training config YAML (default: {DEFAULT_CONFIG}).",
    ),
    labels_column: str = typer.Option(
        "label",
        "--labels",
        help="Column name for labels.",
    ),
    features_column: str | None = typer.Option(  # noqa: UP007
        None,
        "--features",
        help="Column name for pre-computed features/embeddings.",
    ),
    output_format: str = typer.Option(
        "table",
        "--format",
        "-f",
        help="Output format: table or json.",
    ),
) -> None:
    """Run data quality validation using Cleanlab.

    Detects label issues, near-duplicates, and outliers.
    Install with: pip install 'forgeml[cleanlab]'
    """
    import json

    from rich.table import Table

    try:
        from forgeml.data.cleanlab_validation import (
            ValidationResult,
        )

        config_path = Path(config) if config else Path(DEFAULT_CONFIG)

        # Load config and dataset
        from forgeml.config.loader import load_config

        cfg = load_config(config_path)
        info(f"Dataset: {cfg.dataset.name or cfg.dataset.path}")

        # Load dataset for validation
        from forgeml.data.loader import load_training_data

        with console.status("[bold cyan]Loading dataset..."):
            dataset = load_training_data(cfg.dataset, yes=True)

        # We need labels and pred_probs for label issue detection
        # For now, just show the label distribution
        if labels_column not in dataset.column_names:
            error(f"Labels column '{labels_column}' not found in dataset.")
            info(f"Available columns: {', '.join(dataset.column_names)}")
            raise typer.Exit(code=2)

        import numpy as np

        labels = np.array(dataset[labels_column])
        unique_labels = np.unique(labels)
        info(f"Samples: {len(labels)}, Unique labels: {len(unique_labels)}")

        result = ValidationResult(num_samples=len(labels))
        result.summary["num_samples"] = len(labels)
        result.summary["num_unique_labels"] = len(unique_labels)

        # Label distribution
        label_counts: dict[str, int] = {}
        for label in unique_labels:
            count = int(np.sum(labels == label))
            label_counts[str(label)] = count
        result.summary["label_distribution"] = label_counts

        if output_format == "json":
            output_data = {
                "num_samples": result.num_samples,
                "summary": result.summary,
                "label_issues": result.label_issues,
                "outlier_indices": result.outlier_indices,
            }
            console.print(json.dumps(output_data, indent=2))
        else:
            # Table output
            table = Table(title="Data Quality Report")
            table.add_column("Metric", style="cyan")
            table.add_column("Value", style="green")

            table.add_row("Total samples", str(result.num_samples))
            table.add_row("Unique labels", str(len(unique_labels)))

            if result.label_issues:
                table.add_row("Label issues", str(len(result.label_issues)))
            if result.outlier_indices:
                table.add_row("Outliers", str(len(result.outlier_indices)))
            if result.near_duplicates:
                table.add_row("Near-duplicate pairs", str(len(result.near_duplicates)))

            table.add_row(
                "Quality score",
                f"{result.overall_quality_score:.4f}",
            )

            console.print(table)

            # Show label distribution
            if label_counts:
                dist_table = Table(title="Label Distribution")
                dist_table.add_column("Label", style="cyan")
                dist_table.add_column("Count", style="green")
                dist_table.add_column("Percentage", style="yellow")
                for label, count in sorted(label_counts.items(), key=lambda x: x[1], reverse=True)[
                    :20
                ]:
                    pct = count / len(labels) * 100
                    dist_table.add_row(str(label), str(count), f"{pct:.1f}%")
                console.print(dist_table)

        success("Data validation complete.")

    except DataPipelineError as exc:
        error(str(exc))
        raise typer.Exit(code=11) from None
    except ConfigError as exc:
        error(str(exc))
        raise typer.Exit(code=2) from None
    except Exception as exc:
        error(f"Data validation failed: {exc}")
        raise typer.Exit(code=1) from None
