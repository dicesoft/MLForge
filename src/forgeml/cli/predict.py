"""forge predict — run model inference/prediction (thin dispatcher).

Each predict subcommand is implemented in its own module:
  predict_vision.py, predict_ml.py, predict_audio.py,
  predict_multimodal.py, predict_llm.py
"""

from __future__ import annotations

import typer

from forgeml.cli.predict_audio import predict_audio
from forgeml.cli.predict_llm import predict_llm
from forgeml.cli.predict_ml import predict_ml
from forgeml.cli.predict_multimodal import predict_multimodal
from forgeml.cli.predict_vision import predict_vision

predict_app = typer.Typer(
    name="predict",
    help="Run model inference/prediction.",
    no_args_is_help=True,
)

predict_app.command("vision")(predict_vision)
predict_app.command("ml")(predict_ml)
predict_app.command("audio")(predict_audio)
predict_app.command("multimodal")(predict_multimodal)
predict_app.command("llm")(predict_llm)
