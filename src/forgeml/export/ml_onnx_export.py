"""ONNX export for classical ML models (sklearn, XGBoost, LightGBM, CatBoost).

Heavy dependencies (skl2onnx, onnxmltools, xgboost, lightgbm, catboost)
are lazy-imported.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from forgeml.exceptions import ExportError

logger = logging.getLogger(__name__)


def export_sklearn_to_onnx(
    model_path: str | Path,
    output_path: str | Path,
    n_features: int | None = None,
    opset_version: int = 17,
) -> Path:
    """Export a scikit-learn model (joblib) to ONNX format using skl2onnx.

    Args:
        model_path: Path to the saved joblib model file.
        output_path: Path for the output ONNX file.
        n_features: Number of input features. If None, reads from model_meta.json.
        opset_version: ONNX opset version (default: 17).

    Returns:
        Path to the exported ONNX file.

    Raises:
        ExportError: If export fails or dependencies are missing.
    """
    try:
        import joblib
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType
    except ImportError as exc:
        raise ExportError(
            f"Missing required package: {exc}. Install with: pip install skl2onnx"
        ) from exc

    model_path = Path(model_path).resolve()
    output_path = Path(output_path).resolve()

    if not model_path.exists():
        raise ExportError(f"Model file not found: {model_path}")

    # Determine number of features
    if n_features is None:
        meta_path = model_path.parent / "model_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            feature_names = meta.get("feature_names", [])
            n_features = len(feature_names) if feature_names else None

    if n_features is None:
        raise ExportError(
            "Cannot determine number of features. Provide n_features or "
            "ensure model_meta.json exists alongside the model."
        )

    try:
        model = joblib.load(str(model_path))
        initial_type = [("float_input", FloatTensorType([None, n_features]))]

        onnx_model = convert_sklearn(
            model,
            initial_types=initial_type,
            target_opset=opset_version,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "wb") as f:
            f.write(onnx_model.SerializeToString())

        logger.info("sklearn model exported to ONNX: %s", output_path)
        return output_path

    except ExportError:
        raise
    except Exception as exc:
        raise ExportError(f"sklearn ONNX export failed: {exc}") from exc


def export_xgboost_to_onnx(
    model_path: str | Path,
    output_path: str | Path,
    n_features: int | None = None,
    opset_version: int = 17,
) -> Path:
    """Export an XGBoost model to ONNX format.

    Args:
        model_path: Path to the saved XGBoost model (JSON or binary).
        output_path: Path for the output ONNX file.
        n_features: Number of input features.
        opset_version: ONNX opset version.

    Returns:
        Path to the exported ONNX file.

    Raises:
        ExportError: If export fails or dependencies are missing.
    """
    try:
        import onnxmltools
        import xgboost as xgb
        from onnxmltools.convert.common.data_types import FloatTensorType
    except ImportError as exc:
        raise ExportError(
            f"Missing required package: {exc}. Install with: pip install onnxmltools xgboost"
        ) from exc

    model_path = Path(model_path).resolve()
    output_path = Path(output_path).resolve()

    if not model_path.exists():
        raise ExportError(f"Model file not found: {model_path}")

    # Determine problem type and number of features
    meta_path = model_path.parent / "model_meta.json"
    problem_type = "classification"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        problem_type = meta.get("problem_type", "classification")
        if n_features is None:
            feature_names = meta.get("feature_names", [])
            n_features = len(feature_names) if feature_names else None

    if n_features is None:
        raise ExportError("Cannot determine number of features for XGBoost ONNX export.")

    try:
        if problem_type == "classification":
            model = xgb.XGBClassifier()
        else:
            model = xgb.XGBRegressor()
        model.load_model(str(model_path))

        initial_type = [("float_input", FloatTensorType([None, n_features]))]
        onnx_model = onnxmltools.convert_xgboost(
            model,
            initial_types=initial_type,
            target_opset=opset_version,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "wb") as f:
            f.write(onnx_model.SerializeToString())

        logger.info("XGBoost model exported to ONNX: %s", output_path)
        return output_path

    except ExportError:
        raise
    except Exception as exc:
        raise ExportError(f"XGBoost ONNX export failed: {exc}") from exc


def export_lightgbm_to_onnx(
    model_path: str | Path,
    output_path: str | Path,
    n_features: int | None = None,
    opset_version: int = 17,
) -> Path:
    """Export a LightGBM model to ONNX format.

    Args:
        model_path: Path to the saved LightGBM model (txt or joblib).
        output_path: Path for the output ONNX file.
        n_features: Number of input features.
        opset_version: ONNX opset version.

    Returns:
        Path to the exported ONNX file.

    Raises:
        ExportError: If export fails or dependencies are missing.
    """
    try:
        import lightgbm as lgb
        import onnxmltools
        from onnxmltools.convert.common.data_types import FloatTensorType
    except ImportError as exc:
        raise ExportError(
            f"Missing required package: {exc}. Install with: pip install onnxmltools lightgbm"
        ) from exc

    model_path = Path(model_path).resolve()
    output_path = Path(output_path).resolve()

    if not model_path.exists():
        raise ExportError(f"Model file not found: {model_path}")

    # Read metadata
    meta_path = model_path.parent / "model_meta.json"
    if meta_path.exists() and n_features is None:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        feature_names = meta.get("feature_names", [])
        n_features = len(feature_names) if feature_names else None

    if n_features is None:
        raise ExportError("Cannot determine number of features for LightGBM ONNX export.")

    try:
        # Try joblib first (has sklearn wrapper), then raw booster
        model_dir = model_path.parent
        joblib_path = model_dir / "model.joblib"
        if joblib_path.exists():
            import joblib

            model = joblib.load(str(joblib_path))
        else:
            model = lgb.Booster(model_file=str(model_path))

        initial_type = [("float_input", FloatTensorType([None, n_features]))]
        onnx_model = onnxmltools.convert_lightgbm(
            model,
            initial_types=initial_type,
            target_opset=opset_version,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "wb") as f:
            f.write(onnx_model.SerializeToString())

        logger.info("LightGBM model exported to ONNX: %s", output_path)
        return output_path

    except ExportError:
        raise
    except Exception as exc:
        raise ExportError(f"LightGBM ONNX export failed: {exc}") from exc


def export_catboost_to_onnx(
    model_path: str | Path,
    output_path: str | Path,
) -> Path:
    """Export a CatBoost model to ONNX format.

    CatBoost has built-in ONNX export via model.save_model(format="onnx").

    Args:
        model_path: Path to the saved CatBoost model (.cbm file).
        output_path: Path for the output ONNX file.

    Returns:
        Path to the exported ONNX file.

    Raises:
        ExportError: If export fails or dependencies are missing.
    """
    try:
        from catboost import CatBoostClassifier, CatBoostRegressor
    except ImportError as exc:
        raise ExportError(
            f"Missing required package: {exc}. Install with: pip install catboost"
        ) from exc

    model_path = Path(model_path).resolve()
    output_path = Path(output_path).resolve()

    if not model_path.exists():
        raise ExportError(f"Model file not found: {model_path}")

    # Read metadata to determine problem type
    meta_path = model_path.parent / "model_meta.json"
    problem_type = "classification"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        problem_type = meta.get("problem_type", "classification")

    try:
        if problem_type == "classification":
            model = CatBoostClassifier()
        else:
            model = CatBoostRegressor()
        model.load_model(str(model_path))

        output_path.parent.mkdir(parents=True, exist_ok=True)
        model.save_model(
            str(output_path),
            format="onnx",
            export_parameters={"onnx_domain": "ai.catboost"},
        )

        logger.info("CatBoost model exported to ONNX: %s", output_path)
        return output_path

    except ExportError:
        raise
    except Exception as exc:
        raise ExportError(f"CatBoost ONNX export failed: {exc}") from exc
