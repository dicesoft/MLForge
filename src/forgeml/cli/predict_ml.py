"""forge predict ml — classical ML model inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer

from forgeml.cli._error_handler import handle_errors
from forgeml.cli._predict_utils import (
    PredictionKind,
    resolve_model_path,
    save_to_file,
)
from forgeml.cli.console import console, error, info, success, warning

_SKLEARN_ALGORITHMS = {"random_forest", "gradient_boosting", "svm", "logistic_regression", "knn"}


def _resolve_ml_model_path(model: str | None, config_path: str | None) -> str | None:
    """Resolve ML model path, falling back to scanning for model_meta.json."""
    if model:
        return model

    # Try standard resolution first
    resolved = resolve_model_path(None, config_path)
    if resolved:
        return resolved

    # Fall back: scan output dir for model_meta.json
    def _scan_for_meta(output_dir: str) -> str | None:
        out = Path(output_dir)
        if not out.exists():
            return None
        candidates: list[tuple[float, Path]] = []
        for subdir in out.iterdir():
            if not subdir.is_dir():
                continue
            meta = subdir / "model_meta.json"
            if meta.exists():
                candidates.append((meta.stat().st_mtime, subdir))
        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            return str(candidates[0][1])
        return None

    # From explicit config
    if config_path:
        try:
            import yaml

            data = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
            output_dir = data.get("output", {}).get("dir")
            if output_dir:
                found = _scan_for_meta(output_dir)
                if found:
                    return found
        except Exception:
            pass

    # From default config
    from forgeml.constants import DEFAULT_CONFIG

    default_cfg = Path(DEFAULT_CONFIG)
    if default_cfg.exists():
        try:
            import yaml

            data = yaml.safe_load(default_cfg.read_text(encoding="utf-8"))
            output_dir = data.get("output", {}).get("dir")
            if output_dir:
                found = _scan_for_meta(output_dir)
                if found:
                    return found
        except Exception:
            pass

    return None


def _load_ml_model(model_dir: Path) -> tuple[Any, dict[str, Any]]:
    """Load a classical ML model and its metadata from a model directory."""
    meta_path = model_dir / "model_meta.json"
    if not meta_path.exists():
        error(
            f"Not a ForgeML model directory: no model_meta.json in {model_dir}\n"
            "Ensure this directory was created by 'forge train ml'."
        )
        raise typer.Exit(code=1)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    algorithm = meta.get("algorithm", "unknown")
    problem_type = meta.get("problem_type", "classification")

    supported = {"sklearn", "xgboost", "lightgbm", "catboost", "prophet"}
    if algorithm not in supported and algorithm not in _SKLEARN_ALGORITHMS:
        all_supported = sorted(supported | _SKLEARN_ALGORITHMS)
        error(f"Unsupported algorithm: '{algorithm}'.\nSupported: {', '.join(all_supported)}")
        raise typer.Exit(code=1)

    try:
        if algorithm == "sklearn" or algorithm in _SKLEARN_ALGORITHMS:
            import joblib

            model_file = model_dir / "model.joblib"
            if not model_file.exists():
                error(f"Model file not found: {model_file}")
                raise typer.Exit(code=1)
            model_obj = joblib.load(str(model_file))

        elif algorithm == "xgboost":
            import xgboost as xgb

            model_file = model_dir / "model.json"
            if not model_file.exists():
                error(f"Model file not found: {model_file}")
                raise typer.Exit(code=1)
            if problem_type == "regression":
                model_obj = xgb.XGBRegressor()
            else:
                model_obj = xgb.XGBClassifier()
            model_obj.load_model(str(model_file))

        elif algorithm == "lightgbm":
            joblib_path = model_dir / "model.joblib"
            if joblib_path.exists():
                import joblib

                model_obj = joblib.load(str(joblib_path))
            else:
                import lightgbm as lgb

                txt_path = model_dir / "model.txt"
                if not txt_path.exists():
                    error(f"No model.joblib or model.txt found in {model_dir}")
                    raise typer.Exit(code=1)
                model_obj = lgb.Booster(model_file=str(txt_path))

        elif algorithm == "catboost":
            from catboost import CatBoostClassifier, CatBoostRegressor

            model_file = model_dir / "model.cbm"
            if not model_file.exists():
                error(f"Model file not found: {model_file}")
                raise typer.Exit(code=1)
            if problem_type == "regression":
                model_obj = CatBoostRegressor()
            else:
                model_obj = CatBoostClassifier()
            model_obj.load_model(str(model_file))

        else:  # prophet
            from prophet.serialize import model_from_json

            model_file = model_dir / "model.json"
            if not model_file.exists():
                error(f"Model file not found: {model_file}")
                raise typer.Exit(code=1)
            model_json = model_file.read_text(encoding="utf-8")
            model_obj = model_from_json(model_json)

    except ImportError as exc:
        install_hints = {
            "sklearn": "pip install scikit-learn",
            "xgboost": "pip install xgboost",
            "lightgbm": "pip install lightgbm",
            "catboost": "pip install catboost",
            "prophet": "pip install prophet",
        }
        hint = install_hints.get(algorithm, None)
        if hint is None:
            hint = (
                "pip install scikit-learn"
                if algorithm in _SKLEARN_ALGORITHMS
                else f"pip install {algorithm}"
            )
        error(f"Missing required package for {algorithm}: {exc}\nInstall with: {hint}")
        raise typer.Exit(code=1) from None

    return model_obj, meta


# ---------------------------------------------------------------------------
# ML formatters
# ---------------------------------------------------------------------------


def _output_ml_table(predictions: list[dict[str, Any]], problem_type: str) -> None:
    """Display ML predictions as a Rich table."""
    from rich.table import Table

    if problem_type == "timeseries":
        table = Table(
            title="[bold]Forecast[/bold]",
            show_header=True,
            header_style="bold",
        )
        table.add_column("Date", style="cyan")
        table.add_column("Forecast (yhat)", justify="right")
        table.add_column("Lower", justify="right", style="dim")
        table.add_column("Upper", justify="right", style="dim")
        for row in predictions:
            table.add_row(
                str(row["ds"]),
                f"{row['yhat']:.4f}",
                f"{row.get('yhat_lower', ''):.4f}" if row.get("yhat_lower") is not None else "",
                f"{row.get('yhat_upper', ''):.4f}" if row.get("yhat_upper") is not None else "",
            )
        console.print(table)
    else:
        table = Table(
            title="[bold]Predictions[/bold]",
            show_header=True,
            header_style="bold",
        )
        table.add_column("Row", style="dim", width=5)
        table.add_column("Predicted", style="bold")
        if predictions and "probability" in predictions[0]:
            table.add_column("Probability", justify="right")
        for row in predictions:
            cols = [str(row["row"]), str(row["predicted"])]
            if "probability" in row:
                cols.append(f"{row['probability']:.4f}")
            table.add_row(*cols)
        console.print(table)
    console.print()


def _output_ml_json(predictions: list[dict[str, Any]]) -> None:
    """Output ML predictions as JSON."""
    console.print(json.dumps(predictions, indent=2, default=str))


def _output_ml_csv(predictions: list[dict[str, Any]], problem_type: str) -> None:
    """Output ML predictions as CSV."""
    if problem_type == "timeseries":
        console.print("ds,yhat,yhat_lower,yhat_upper")
        for row in predictions:
            lower = row.get("yhat_lower", "")
            upper = row.get("yhat_upper", "")
            lower_s = f"{lower:.4f}" if lower != "" and lower is not None else ""
            upper_s = f"{upper:.4f}" if upper != "" and upper is not None else ""
            console.print(f"{row['ds']},{row['yhat']:.4f},{lower_s},{upper_s}")
    else:
        has_prob = predictions and "probability" in predictions[0]
        header = "row,predicted"
        if has_prob:
            header += ",probability"
        console.print(header)
        for row in predictions:
            line = f"{row['row']},{row['predicted']}"
            if has_prob:
                line += f",{row['probability']:.4f}"
            console.print(line)


# ---------------------------------------------------------------------------
# predict ml command
# ---------------------------------------------------------------------------


@handle_errors
def predict_ml(
    input_path: str | None = typer.Argument(  # noqa: UP007
        None,
        help="Path to CSV/Parquet file with feature columns. "
        "Required for classification/regression; optional for Prophet with --periods.",
    ),
    model: str | None = typer.Option(  # noqa: UP007
        None,
        "--model",
        "-m",
        help="Path to trained model directory (containing model_meta.json).",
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
    periods: int | None = typer.Option(  # noqa: UP007
        None,
        "--periods",
        help="Prophet only: number of future periods to forecast.",
    ),
    output: str | None = typer.Option(  # noqa: UP007
        None,
        "--output",
        "-o",
        help="Save predictions to file (supported: .json, .jsonl, .csv, .txt).",
    ),
) -> None:
    """Run classical ML model inference on tabular data.

    Supports sklearn, XGBoost, LightGBM, CatBoost, and Prophet models
    trained with ``forge train ml``.
    """
    # Resolve model path
    model_path_str = _resolve_ml_model_path(model, config)
    if model_path_str is None:
        error(
            "No model path specified. Use --model <path> or --config <forge.yaml> "
            "to auto-detect from output directory."
        )
        raise typer.Exit(code=1)

    model_dir = Path(model_path_str)
    if not model_dir.exists():
        error(f"Model path does not exist: {model_dir}")
        raise typer.Exit(code=1)

    # Read metadata early (before heavy model loading) for input validation
    meta_path = model_dir / "model_meta.json"
    if not meta_path.exists():
        error(
            f"Not a ForgeML model directory: no model_meta.json in {model_dir}\n"
            "Ensure this directory was created by 'forge train ml'."
        )
        raise typer.Exit(code=1)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    algorithm = meta.get("algorithm", "unknown")
    problem_type = meta.get("problem_type", "classification")
    feature_names: list[str] = meta.get("feature_names", [])

    info(f"Algorithm: {algorithm}, Problem type: {problem_type}")

    # --- Validate inputs before loading model ---

    if algorithm == "prophet":
        if not input_path and not periods:
            error(
                "Prophet requires either an input file with dates or --periods N.\n"
                "Examples:\n"
                "  forge predict ml dates.csv --model ./output/run-id --periods 30\n"
                "  forge predict ml --model ./output/run-id --periods 30"
            )
            raise typer.Exit(code=1)
        if input_path:
            input_p = Path(input_path)
            if not input_p.exists():
                error(f"Input file does not exist: {input_path}")
                raise typer.Exit(code=1)
    else:
        if not input_path:
            error("Input data file is required for classification/regression models.")
            raise typer.Exit(code=1)
        input_p = Path(input_path)
        if not input_p.exists():
            error(f"Input file does not exist: {input_path}")
            raise typer.Exit(code=1)

    # For non-prophet, validate feature columns early
    if algorithm != "prophet" and feature_names:
        try:
            import pandas as pd
        except ImportError:
            error("pandas is required. Install with: pip install pandas")
            raise typer.Exit(code=1) from None

        if input_p.suffix.lower() == ".parquet":
            df = pd.read_parquet(input_p)
        else:
            df = pd.read_csv(input_p)

        missing = [c for c in feature_names if c not in df.columns]
        if missing:
            error(
                f"Input data is missing expected feature columns:\n"
                f"  Expected: {', '.join(feature_names)}\n"
                f"  Missing:  {', '.join(missing)}\n"
                f"  Found:    {', '.join(df.columns)}"
            )
            raise typer.Exit(code=1)

    # --- Load model ---
    with console.status("[bold cyan]Loading model..."):
        model_obj, meta = _load_ml_model(model_dir)

    info(f"Model loaded: {model_dir}")

    # Prophet time series path
    if algorithm == "prophet":
        try:
            import pandas as pd
        except ImportError:
            error("pandas is required. Install with: pip install pandas")
            raise typer.Exit(code=1) from None

        if input_path:
            input_p = Path(input_path)
            if input_p.suffix.lower() == ".parquet":
                df = pd.read_parquet(input_p)
            else:
                df = pd.read_csv(input_p)
            # Use ds column from input
            ds_col = meta.get("ds_column", "ds")
            if ds_col not in df.columns and "ds" not in df.columns:
                error(
                    f"Input data must have a '{ds_col}' date column.\n"
                    f"Columns found: {', '.join(df.columns)}"
                )
                raise typer.Exit(code=1)
            if ds_col in df.columns:
                df = df.rename(columns={ds_col: "ds"})
            future = df[["ds"]]
        else:
            future = model_obj.make_future_dataframe(periods=periods)

        info(f"Forecasting {len(future)} periods...")
        console.print()

        forecast = model_obj.predict(future)
        predictions = []
        for _, row in forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].iterrows():
            predictions.append(
                {
                    "ds": str(row["ds"]),
                    "yhat": float(row["yhat"]),
                    "yhat_lower": float(row["yhat_lower"]),
                    "yhat_upper": float(row["yhat_upper"]),
                }
            )

        if output_format == "json":
            _output_ml_json(predictions)
        elif output_format == "csv":
            _output_ml_csv(predictions, "timeseries")
        else:
            _output_ml_table(predictions, "timeseries")

        if output:
            save_to_file(predictions, output, PredictionKind.ML_TIMESERIES)

        success(f"Forecast {len(predictions)} periods.")
        return

    # Classification / regression path
    try:
        import pandas as pd
    except ImportError:
        error("pandas is required. Install with: pip install pandas")
        raise typer.Exit(code=1) from None

    if input_p.suffix.lower() == ".parquet":
        df = pd.read_parquet(input_p)
    else:
        df = pd.read_csv(input_p)

    # Select feature columns
    if feature_names:
        X = df[feature_names]  # noqa: N806
    else:
        X = df  # noqa: N806

    # Warn on non-numeric columns
    non_numeric = X.select_dtypes(exclude=["number"]).columns.tolist()
    if non_numeric:
        warning(f"Non-numeric columns found and may cause errors: {', '.join(non_numeric)}")

    info(f"Input: {len(df)} rows, {len(X.columns)} features")
    console.print()

    # Predict
    with console.status("[bold cyan]Running predictions..."):
        y_pred = model_obj.predict(X)

        # Try to get probabilities for classification
        proba = None
        if problem_type == "classification" and hasattr(model_obj, "predict_proba"):
            try:
                proba = model_obj.predict_proba(X)
            except Exception:
                pass

    predictions = []
    for i, pred_val in enumerate(y_pred):
        row_data: dict[str, Any] = {"row": i + 1, "predicted": pred_val}
        if proba is not None:
            row_data["probability"] = float(proba[i].max())
        predictions.append(row_data)

    if output_format == "json":
        _output_ml_json(predictions)
    elif output_format == "csv":
        _output_ml_csv(predictions, problem_type)
    else:
        _output_ml_table(predictions, problem_type)

    if output:
        save_to_file(predictions, output, PredictionKind.ML_CLASSIFICATION)

    success(f"Predicted {len(predictions)} rows.")
