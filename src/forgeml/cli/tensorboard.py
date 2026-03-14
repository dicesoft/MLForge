"""forge tensorboard — launch TensorBoard for post-training analysis."""

from __future__ import annotations

from pathlib import Path

import typer

from forgeml.cli.console import console, error, info, success, warning
from forgeml.constants import DEFAULT_CONFIG

tensorboard_app = typer.Typer(
    name="tensorboard",
    help="Launch TensorBoard to visualise training logs.",
    invoke_without_command=True,
)


def _resolve_log_dir(explicit: str | None) -> Path | None:
    """Resolve the TensorBoard log directory.

    Priority:
        1. Explicit --log-dir argument
        2. monitoring.log_dir from forge.yaml in cwd
        3. output.dir from forge.yaml in cwd
        4. ./output/ fallback

    Returns:
        Resolved Path, or None if nothing found.
    """
    if explicit:
        return Path(explicit)

    # Try to read forge.yaml for log_dir or output.dir
    config_path = Path(DEFAULT_CONFIG)
    if config_path.exists():
        try:
            import yaml

            data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                # Check monitoring.log_dir
                mon = data.get("monitoring", {})
                if isinstance(mon, dict) and mon.get("log_dir"):
                    return Path(mon["log_dir"])
                # Check output.dir
                out = data.get("output", {})
                if isinstance(out, dict) and out.get("dir"):
                    return Path(out["dir"])
        except Exception:
            pass  # Fall through to default

    # Fallback
    fallback = Path("output")
    if fallback.is_dir():
        return fallback

    return None


@tensorboard_app.callback(invoke_without_command=True)
def launch(
    log_dir: str | None = typer.Option(  # noqa: UP007
        None,
        "--log-dir",
        "-d",
        help="Directory containing TensorBoard event files. Auto-detected if omitted.",
    ),
    port: int = typer.Option(
        6006,
        "--port",
        "-p",
        help="Port to run TensorBoard on.",
    ),
    no_browser: bool = typer.Option(
        False,
        "--no-browser",
        help="Don't automatically open the browser.",
    ),
) -> None:
    """Launch TensorBoard for visualising training logs.

    Auto-detects the log directory from forge.yaml, or specify --log-dir explicitly.
    """
    resolved = _resolve_log_dir(log_dir)
    if resolved is None:
        error(
            "Could not find a log directory. "
            "Specify --log-dir or ensure forge.yaml exists with output.dir set."
        )
        raise typer.Exit(code=1)

    resolved = resolved.resolve()
    if not resolved.is_dir():
        error(f"Log directory does not exist: {resolved}")
        raise typer.Exit(code=1)

    # Check for TensorBoard event files
    event_files = list(resolved.rglob("events.out.tfevents.*"))
    if not event_files:
        warning(f"No TensorBoard event files found in: {resolved}")
        warning("Train a model first with TensorBoard enabled (monitoring.tensorboard: true).")
        raise typer.Exit(code=1)

    info(f"Found {len(event_files)} event file(s) in: {resolved}")

    # Launch TensorBoard
    try:
        from forgeml.monitoring.tensorboard import launch_tensorboard

        proc, url = launch_tensorboard(
            log_dir=str(resolved),
            port=port,
            open_browser=not no_browser,
        )
    except RuntimeError as exc:
        error(str(exc))
        raise typer.Exit(code=1) from None

    if proc is None:
        error("Failed to start TensorBoard process.")
        raise typer.Exit(code=1)

    success(f"TensorBoard running at: {url}")
    info("Press Ctrl+C to stop.")
    console.print()

    # Block until user interrupts
    try:
        while True:
            exit_code = proc.poll()
            if exit_code is not None:
                if exit_code != 0:
                    error(f"TensorBoard exited with code {exit_code}")
                    raise typer.Exit(code=1)
                break
            import time

            time.sleep(1)
    except KeyboardInterrupt:
        console.print()
        info("Stopping TensorBoard...")
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        success("TensorBoard stopped.")
