"""forge publish — HuggingFace Hub publishing commands."""

from __future__ import annotations

from pathlib import Path

import typer

publish_app = typer.Typer(
    name="publish",
    help="Publish models to model hubs.",
    no_args_is_help=True,
)


@publish_app.command("hf")
def publish_hf(
    model: str = typer.Option(
        ...,
        "--model",
        "-m",
        help="Path to model directory to publish.",
    ),
    repo_id: str | None = typer.Option(  # noqa: UP007
        None,
        "--repo-id",
        "-r",
        help="HuggingFace repo ID (e.g. username/model-name). Auto-derived if omitted.",
    ),
    private: bool = typer.Option(
        False,
        "--private",
        help="Create a private repository.",
    ),
    message: str = typer.Option(
        "Upload model via ForgeML",
        "--message",
        help="Commit message for the upload.",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Skip confirmation prompt.",
    ),
) -> None:
    """Publish a model to the HuggingFace Hub.

    Uploads the model directory with chunked upload and resume support.
    Requires a HuggingFace token (HF_TOKEN env var or huggingface-cli login).
    """
    from forgeml.cli import callbacks
    from forgeml.cli.console import console, error, info, success, warning
    from forgeml.exceptions import PublishingError

    model_path = Path(model).resolve()
    if not model_path.exists():
        error(f"Model path does not exist: {model_path}")
        raise typer.Exit(code=8)

    if not model_path.is_dir():
        error(f"Model path is not a directory: {model_path}")
        raise typer.Exit(code=8)

    # Validate token before showing stats
    try:
        from forgeml.publishing.hub import _get_hf_token, _validate_token
    except ImportError:
        error("huggingface-hub is required for publishing. Install with: pip install forgeml[hub]")
        raise typer.Exit(code=8) from None

    try:
        token = _get_hf_token()
        username = _validate_token(token)
    except PublishingError as exc:
        error(str(exc))
        raise typer.Exit(code=8) from None

    # Derive repo_id
    actual_repo_id = repo_id or f"{username}/{model_path.name}"

    # Show file stats
    from forgeml.publishing.hub import get_folder_stats

    file_count, total_mb = get_folder_stats(model_path)
    if file_count == 0:
        error(f"No files found in model directory: {model_path}")
        raise typer.Exit(code=8)

    info(f"Model: {model_path}")
    info(f"Repo: {actual_repo_id}")
    info(f"Visibility: {'private' if private else 'public'}")
    info(f"Files: {file_count} ({total_mb:.1f} MB)")
    console.print()

    if total_mb > 5000:
        warning("Large upload detected. Upload supports resume if interrupted.")

    # Confirm before publishing
    if not yes and not callbacks.non_interactive:
        proceed = typer.confirm("Publish to HuggingFace Hub?", default=True)
        if not proceed:
            info("Publishing cancelled.")
            raise typer.Exit(code=0)

    # Upload
    try:
        from forgeml.publishing.hub import publish_to_hub

        with console.status("[cyan]Uploading to HuggingFace Hub...[/cyan]"):
            url = publish_to_hub(
                model_path=model_path,
                repo_id=actual_repo_id,
                private=private,
                commit_message=message,
                token=token,
            )
    except PublishingError as exc:
        error(str(exc))
        raise typer.Exit(code=8) from None

    console.print()
    success(f"Model published: {url}")
    console.print()
    console.print("[bold]Next steps:[/bold]")
    console.print(f"  View: [cyan]{url}[/cyan]")
    console.print(f"  Clone: [cyan]git clone https://huggingface.co/{actual_repo_id}[/cyan]")


@publish_app.command("modelcard")
def publish_modelcard(
    model: str = typer.Option(
        ...,
        "--model",
        "-m",
        help="Path to model directory (must contain forge.yaml or config next to it).",
    ),
    config_path: str | None = typer.Option(  # noqa: UP007
        None,
        "--config",
        "-c",
        help="Path to forge.yaml config. Auto-detected from model dir if omitted.",
    ),
    repo_id: str = typer.Option(
        "",
        "--repo-id",
        "-r",
        help="HuggingFace repo ID for the usage snippet. Optional.",
    ),
    license_id: str = typer.Option(
        "apache-2.0",
        "--license",
        "-l",
        help="License identifier for the model card.",
    ),
    output: str | None = typer.Option(  # noqa: UP007
        None,
        "--output",
        "-o",
        help="Output path for README.md. Defaults to <model>/README.md.",
    ),
    auto_hardware: bool = typer.Option(
        True,
        "--auto-hardware/--no-auto-hardware",
        help="Auto-detect hardware info for the model card.",
    ),
) -> None:
    """Generate a model card README.md for a trained model.

    Reads the training config and optionally auto-detects hardware
    to produce a rich model card suitable for HuggingFace Hub.
    """
    from forgeml.cli.console import error, info, success

    model_path = Path(model).resolve()
    if not model_path.exists():
        error(f"Model path does not exist: {model_path}")
        raise typer.Exit(code=8)

    # Locate config
    cfg_file: Path | None = None
    if config_path:
        cfg_file = Path(config_path).resolve()
    else:
        # Try common locations
        for candidate in [
            model_path / "forge.yaml",
            model_path / "forge.yml",
            model_path.parent / "forge.yaml",
            model_path.parent / "forge.yml",
        ]:
            if candidate.exists():
                cfg_file = candidate
                break

    if cfg_file is None or not cfg_file.exists():
        error(
            "Could not find forge.yaml config. "
            "Pass --config explicitly or place forge.yaml in the model directory."
        )
        raise typer.Exit(code=8)

    # Load config
    try:
        from forgeml.config.loader import load_config

        config = load_config(cfg_file)
    except Exception as exc:
        error(f"Failed to load config: {exc}")
        raise typer.Exit(code=8) from None

    # Gather metrics from train_result.json if present
    metrics: dict[str, float] = {}
    result_file = model_path / "train_result.json"
    if result_file.exists():
        import json

        try:
            data = json.loads(result_file.read_text(encoding="utf-8"))
            metrics = {k: v for k, v in data.get("metrics", {}).items()}
            info(f"Loaded metrics from {result_file}")
        except Exception:
            pass

    # Hardware info
    hardware_info: dict[str, object] = {}
    if auto_hardware:
        from forgeml.publishing.model_card import detect_hardware_info

        hardware_info = detect_hardware_info()

    # Generate
    from forgeml.publishing.model_card import generate_model_card

    card_content = generate_model_card(
        config=config,
        repo_id=repo_id,
        metrics=metrics,
        hardware_info=hardware_info,
        license_id=license_id,
    )

    # Write output
    if output:
        out_path = Path(output).resolve()
    else:
        out_path = model_path / "README.md"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(card_content, encoding="utf-8")
    success(f"Model card written to: {out_path}")
