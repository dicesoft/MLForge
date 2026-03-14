"""ForgeML CLI — Typer application factory."""

from __future__ import annotations

import typer

from forgeml.cli.callbacks import (
    json_callback,
    no_color_callback,
    non_interactive_callback,
    quiet_callback,
    verbose_callback,
    version_callback,
)

# Root application
app = typer.Typer(
    name="forge",
    help="[bold]ForgeML[/bold] -- Universal CLI ML & LLM Training Toolkit.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Show version and exit.",
        callback=version_callback,
        is_eager=True,
    ),
    verbose: int = typer.Option(
        0,
        "--verbose",
        "-v",
        count=True,
        help="Increase verbosity (-v, -vv).",
        callback=verbose_callback,
        is_eager=True,
    ),
    quiet: bool = typer.Option(
        False,
        "--quiet",
        help="Suppress all output except errors.",
        callback=quiet_callback,
        is_eager=True,
    ),
    no_color: bool = typer.Option(
        False,
        "--no-color",
        help="Disable color output (also respects NO_COLOR env var).",
        callback=no_color_callback,
        is_eager=True,
    ),
    json: bool = typer.Option(
        False,
        "--json",
        help="Output results as JSON.",
        callback=json_callback,
        is_eager=True,
    ),
    non_interactive: bool = typer.Option(
        False,
        "--non-interactive",
        "--batch",
        help="Disable interactive prompts (implies --yes).",
        callback=non_interactive_callback,
        is_eager=True,
    ),
) -> None:
    """ForgeML -- Universal CLI ML & LLM Training Toolkit."""


def create_app() -> typer.Typer:
    """Create and wire the full Typer application with all sub-commands.

    Returns:
        The fully configured Typer app.
    """
    from forgeml.cli.chat import chat_app
    from forgeml.cli.config_cmd import config_app
    from forgeml.cli.convert import convert_app
    from forgeml.cli.data import data_app
    from forgeml.cli.eval import eval_app
    from forgeml.cli.hardware import hardware_app
    from forgeml.cli.init_cmd import init_command
    from forgeml.cli.plugin import plugin_app
    from forgeml.cli.predict import predict_app
    from forgeml.cli.publish import publish_app
    from forgeml.cli.run import run_app
    from forgeml.cli.serve import serve_app
    from forgeml.cli.status import status_app
    from forgeml.cli.tensorboard import tensorboard_app
    from forgeml.cli.train import train_app

    app.add_typer(train_app, name="train")
    app.add_typer(data_app, name="data")
    app.add_typer(hardware_app, name="hardware")
    app.command("init")(init_command)
    app.add_typer(config_app, name="config")
    app.add_typer(convert_app, name="convert")
    app.add_typer(serve_app, name="serve")
    app.add_typer(chat_app, name="chat")
    app.add_typer(tensorboard_app, name="tensorboard")
    app.add_typer(eval_app, name="eval")
    app.add_typer(publish_app, name="publish")
    app.add_typer(predict_app, name="predict")
    app.add_typer(run_app, name="run")
    app.add_typer(plugin_app, name="plugin")
    app.add_typer(status_app, name="status")

    return app
