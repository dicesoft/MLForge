"""forge predict audio — audio model inference (ASR and classification)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer

from forgeml.cli._error_handler import handle_errors
from forgeml.cli._predict_utils import (
    _AUDIO_EXTENSIONS,
    PredictionKind,
    collect_audio_files,
    output_csv,
    output_json,
    output_table,
    resolve_model_path,
    save_to_file,
    suppress_tqdm,
)
from forgeml.cli.console import console, error, info, success, warning

# ---------------------------------------------------------------------------
# ASR formatters
# ---------------------------------------------------------------------------


def _output_asr_table(results: list[dict[str, str]]) -> None:
    """Display ASR transcriptions as a Rich table."""
    from rich.table import Table

    table = Table(
        title="[bold]Transcriptions[/bold]",
        show_header=True,
        header_style="bold",
    )
    table.add_column("File", style="cyan")
    table.add_column("Transcription")
    for r in results:
        table.add_row(Path(r["file"]).name, r["transcription"])
    console.print(table)
    console.print()


def _output_asr_json(results: list[dict[str, str]]) -> None:
    """Output ASR transcriptions as JSON."""
    console.print(json.dumps(results, indent=2))


def _output_asr_csv(results: list[dict[str, str]]) -> None:
    """Output ASR transcriptions as CSV."""
    console.print("file,transcription")
    for r in results:
        # Escape commas/quotes in transcription
        text = r["transcription"].replace('"', '""')
        console.print(f'{Path(r["file"]).name},"{text}"')


# ---------------------------------------------------------------------------
# Internal ASR/Classification inference
# ---------------------------------------------------------------------------


def _predict_audio_asr(
    audio_files: list[Path],
    model_path: Path,
    language: str | None,
    output_format: str,
    output: str | None = None,
) -> None:
    """Run ASR inference on audio files."""
    try:
        from transformers import pipeline
    except ImportError as exc:
        error(f"Missing required package: {exc}. Install with: pip install transformers")
        raise typer.Exit(code=1) from None

    with console.status("[bold cyan]Loading ASR pipeline..."), suppress_tqdm():
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"

        try:
            pipe = pipeline(
                "automatic-speech-recognition",
                model=str(model_path),
                device=device,
            )
        except Exception as exc:
            error(f"Failed to load ASR model: {exc}")
            raise typer.Exit(code=1) from None

    results: list[dict[str, str]] = []
    generate_kwargs = {"language": language} if language else {}

    with console.status("[bold cyan]Transcribing..."):
        for audio_file in audio_files:
            try:
                result = pipe(
                    str(audio_file),
                    generate_kwargs=generate_kwargs if generate_kwargs else None,
                )
                results.append(
                    {
                        "file": str(audio_file),
                        "transcription": result["text"],
                    }
                )
            except Exception as exc:
                warning(f"Failed to transcribe {audio_file.name}: {exc}")
                results.append(
                    {
                        "file": str(audio_file),
                        "transcription": f"[ERROR: {exc}]",
                    }
                )

    if output_format == "json":
        _output_asr_json(results)
    elif output_format == "csv":
        _output_asr_csv(results)
    else:
        _output_asr_table(results)

    if output:
        save_to_file(results, output, PredictionKind.AUDIO_ASR, source_key="file")

    success(f"Transcribed {len(audio_files)} file(s).")


def _predict_audio_classification(
    audio_files: list[Path],
    model_path: Path,
    top_k: int,
    output_format: str,
    output: str | None = None,
) -> None:
    """Run audio classification inference."""
    try:
        import torch
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
    except ImportError as exc:
        error(f"Missing required package: {exc}. Install with: pip install torch transformers")
        raise typer.Exit(code=1) from None

    try:
        import librosa
    except ImportError:
        error("librosa is required for audio classification. Install with: pip install librosa")
        raise typer.Exit(code=1) from None

    with console.status("[bold cyan]Loading model..."), suppress_tqdm():
        try:
            feature_extractor = AutoFeatureExtractor.from_pretrained(model_path)
            model_obj = AutoModelForAudioClassification.from_pretrained(model_path)
            model_obj.eval()
        except Exception as exc:
            error(f"Failed to load audio classification model: {exc}")
            raise typer.Exit(code=1) from None

    all_predictions: list[dict[str, Any]] = []

    with console.status("[bold cyan]Running inference..."):
        for audio_file in audio_files:
            try:
                audio, sr = librosa.load(str(audio_file), sr=feature_extractor.sampling_rate)
                inputs = feature_extractor(audio, sampling_rate=sr, return_tensors="pt")

                with torch.no_grad():
                    logits = model_obj(**inputs).logits
                    probs = torch.nn.functional.softmax(logits, dim=-1)
                    top_probs, top_indices = torch.topk(probs[0], min(top_k, probs.shape[-1]))

                predictions = []
                for prob, idx in zip(top_probs, top_indices):
                    label = model_obj.config.id2label.get(idx.item(), f"class_{idx.item()}")
                    predictions.append({"label": label, "confidence": prob.item()})

                all_predictions.append({"file": str(audio_file), "predictions": predictions})
            except Exception as exc:
                warning(f"Failed to process {audio_file.name}: {exc}")
                all_predictions.append(
                    {
                        "file": str(audio_file),
                        "predictions": [],
                        "error": str(exc),
                    }
                )

    if output_format == "json":
        output_json(all_predictions)
    elif output_format == "csv":
        output_csv(all_predictions, source_key="file")
    else:
        output_table(all_predictions, source_key="file")

    if output:
        save_to_file(
            all_predictions, output, PredictionKind.AUDIO_CLASSIFICATION, source_key="file"
        )

    success(f"Processed {len(audio_files)} file(s).")


# ---------------------------------------------------------------------------
# predict audio command
# ---------------------------------------------------------------------------


@handle_errors
def predict_audio(
    input_path: str = typer.Argument(
        ...,
        help="Path to an audio file or directory (.wav, .mp3, .flac, .ogg, .opus, .m4a).",
    ),
    model: str | None = typer.Option(  # noqa: UP007
        None,
        "--model",
        "-m",
        help="Path to trained audio model directory.",
    ),
    config: str | None = typer.Option(  # noqa: UP007
        None,
        "--config",
        "-c",
        help="Path to forge config YAML to auto-detect model from output.dir.",
    ),
    output_format: str = typer.Option(
        "table",
        "--format",
        "-f",
        help="Output format: table, json, or csv.",
    ),
    top_k: int = typer.Option(
        5,
        "--top-k",
        "-k",
        help="Top-k predictions for classification (ignored for ASR).",
    ),
    language: str | None = typer.Option(  # noqa: UP007
        None,
        "--language",
        "-l",
        help="ASR language hint (e.g. 'en', 'fr').",
    ),
    output: str | None = typer.Option(  # noqa: UP007
        None,
        "--output",
        "-o",
        help="Save predictions to file (supported: .json, .jsonl, .csv, .txt).",
    ),
) -> None:
    """Run audio model inference (ASR transcription or classification).

    Auto-detects whether the model is an ASR (Whisper) or audio classification
    model from its config.json.
    """
    input_p = Path(input_path)
    if not input_p.exists():
        error(f"Input path does not exist: {input_path}")
        raise typer.Exit(code=1)

    # Collect audio files
    audio_files = collect_audio_files(input_p)
    if not audio_files:
        error(
            f"No audio files found at: {input_path}\n"
            f"Supported formats: {', '.join(sorted(_AUDIO_EXTENSIONS))}"
        )
        raise typer.Exit(code=1)

    # Resolve model path
    model_path_str = resolve_model_path(model, config)
    if model_path_str is None:
        error(
            "No model path specified. Use --model <path> or --config <forge.yaml> "
            "to auto-detect from output directory."
        )
        raise typer.Exit(code=1)

    model_path = Path(model_path_str)
    if not model_path.exists():
        error(f"Model path does not exist: {model_path}")
        raise typer.Exit(code=1)

    # Detect mode from config.json
    config_file = model_path / "config.json"
    if not config_file.exists():
        error(
            f"No config.json found in {model_path}. "
            "Ensure this is a valid HuggingFace model directory."
        )
        raise typer.Exit(code=1)

    model_config = json.loads(config_file.read_text(encoding="utf-8"))
    architectures = model_config.get("architectures", [])
    arch_str = " ".join(architectures).lower()

    is_asr = "conditionalgeneration" in arch_str
    mode_label = "ASR" if is_asr else "Classification"

    info(f"Model loaded: {model_path}")
    info(f"Mode: {mode_label}")
    info(f"Audio files: {len(audio_files)}")
    console.print()

    if is_asr:
        _predict_audio_asr(audio_files, model_path, language, output_format, output)
    else:
        _predict_audio_classification(audio_files, model_path, top_k, output_format, output)
