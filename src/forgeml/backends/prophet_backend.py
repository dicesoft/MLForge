"""Prophet backend for time series forecasting."""

from __future__ import annotations

import importlib.util
import json
import logging
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from forgeml.backends.base import TabularBackend
from forgeml.backends.registry import register_backend
from forgeml.backends.result import TrainResult
from forgeml.exceptions import BackendError

if TYPE_CHECKING:
    from forgeml.backends.callbacks import TrainingCallback
    from forgeml.config.models import ForgeConfig

logger = logging.getLogger(__name__)


class ProphetBackend(TabularBackend):
    """Prophet time series forecasting backend.

    Expects data with 'ds' (datetime) and 'y' (value) columns in
    standard Prophet format.
    """

    extra_name = "timeseries"
    priority = 40

    @property
    def name(self) -> str:
        return "prophet"

    @property
    def supported_tasks(self) -> list[str]:
        return ["tabular/timeseries"]

    def check_requirements(self) -> bool:
        return importlib.util.find_spec("prophet") is not None

    def train(
        self,
        config: ForgeConfig,
        dataset: Any,
        callbacks: list[TrainingCallback] | None = None,
        log_file: str | None = None,
        quiet: bool = False,
        run_id: str | None = None,
        baseline: bool = False,
    ) -> TrainResult:
        """Train a Prophet model for time series forecasting."""
        callbacks = callbacks or []
        run_id = run_id or uuid.uuid4().hex[:8]
        start_time = time.time()

        try:
            import numpy as np
            import pandas as pd
            from prophet import Prophet
            from prophet.serialize import model_to_json
        except ImportError as exc:
            raise BackendError(
                f"Missing required package: {exc}. Install with: pip install 'forgeml[timeseries]'"
            ) from exc

        output_dir = Path(config.output.dir) / run_id
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            for cb in callbacks:
                cb.on_train_begin(config=config, run_id=run_id)

            # Prophet expects a DataFrame with 'ds' and 'y' columns
            # Try to reconstruct from TabularLoader output
            X_train = dataset["X_train"]  # noqa: N806
            y_train = dataset["y_train"]
            feature_names = dataset.get("feature_names", [])

            # Build DataFrame
            df_train = pd.DataFrame(X_train, columns=feature_names)
            target_name = dataset.get("target_name", "target")
            df_train[target_name] = y_train

            # Detect ds/y columns
            ds_col = None
            y_col = target_name

            for col in feature_names:
                if col.lower() in ("ds", "date", "datetime", "timestamp"):
                    ds_col = col
                    break

            if ds_col is None:
                # Use first column as date if no explicit date column
                if len(feature_names) > 0:
                    ds_col = feature_names[0]
                else:
                    raise BackendError(
                        "Prophet requires a date column (ds). No suitable column found."
                    )

            # Prepare Prophet-format DataFrame
            prophet_df = pd.DataFrame(
                {
                    "ds": pd.to_datetime(df_train[ds_col]),
                    "y": df_train[y_col].astype(float),
                }
            )

            # Train Prophet
            model = Prophet()
            model.fit(prophet_df)

            # Save model
            model_save_path = str(output_dir / "model.json")
            model_json = model_to_json(model)
            Path(model_save_path).write_text(model_json, encoding="utf-8")

            # Save metadata
            meta_path = output_dir / "model_meta.json"
            meta_path.write_text(
                json.dumps(
                    {
                        "algorithm": "prophet",
                        "problem_type": "timeseries",
                        "ds_column": ds_col,
                        "y_column": y_col,
                        "feature_names": feature_names,
                        "target_name": target_name,
                    }
                ),
                encoding="utf-8",
            )

            duration = time.time() - start_time

            # Calculate in-sample metrics
            in_sample = model.predict(prophet_df)
            y_actual = prophet_df["y"].values
            y_pred = in_sample["yhat"].values

            mae = float(np.mean(np.abs(y_actual - y_pred)))
            rmse = float(np.sqrt(np.mean((y_actual - y_pred) ** 2)))
            ss_res = np.sum((y_actual - y_pred) ** 2)
            ss_tot = np.sum((y_actual - np.mean(y_actual)) ** 2)
            r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0

            metrics: dict[str, float] = {
                "train_mae": mae,
                "train_rmse": rmse,
                "train_r2": r2,
            }

            for cb in callbacks:
                cb.on_epoch_end(epoch=1, metrics=metrics)
            for cb in callbacks:
                cb.on_save(path=model_save_path)

            return TrainResult(
                model_path=model_save_path,
                metrics=metrics,
                run_id=run_id,
                artifacts=[str(output_dir)],
                duration_seconds=duration,
                checkpoint_path=model_save_path,
            )

        except BackendError:
            raise
        except Exception as exc:
            raise BackendError(f"Prophet training failed: {exc}") from exc

    def predict(self, model_path: str, data: Any) -> Any:
        """Generate forecasts with Prophet model."""
        from prophet.serialize import model_from_json

        model_json = Path(model_path).read_text(encoding="utf-8")
        model = model_from_json(model_json)

        import pandas as pd

        if isinstance(data, pd.DataFrame):
            future = data
        elif isinstance(data, int):
            future = model.make_future_dataframe(periods=data)
        else:
            future = model.make_future_dataframe(periods=30)

        forecast = model.predict(future)
        return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]]

    def feature_importance(self, model_path: str) -> dict[str, float]:
        """Prophet doesn't have traditional feature importance."""
        return {}

    def export_model(self, model_path: str, output_path: str, fmt: str = "json") -> str:
        """Export Prophet model."""
        import shutil

        shutil.copy2(model_path, output_path)
        return output_path

    def estimate_resources(self, config: ForgeConfig) -> dict[str, Any]:
        """Prophet uses minimal resources."""
        return {
            "vram_mb": 0,
            "disk_mb": 50,
            "estimated_time_minutes": 0,
        }


# Self-register when imported
register_backend("prophet", ProphetBackend)
