"""forge train — training commands (thin dispatcher).

Each train subcommand is implemented in its own module:
  train_llm.py, train_vision.py, train_audio.py,
  train_multimodal.py, train_ml.py
"""

from __future__ import annotations

import typer

from forgeml.cli.train_audio import train_audio
from forgeml.cli.train_llm import train_llm
from forgeml.cli.train_ml import train_ml
from forgeml.cli.train_multimodal import train_multimodal
from forgeml.cli.train_vision import train_vision

train_app = typer.Typer(
    name="train",
    help="Train ML models.",
    no_args_is_help=True,
)

train_app.command("llm")(train_llm)
train_app.command("vision")(train_vision)
train_app.command("audio")(train_audio)
train_app.command("multimodal")(train_multimodal)
train_app.command("ml")(train_ml)
