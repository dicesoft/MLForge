"""LightGBM backend for tabular classification and regression."""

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


class LightGBMBackend(TabularBackend):
    """LightGBM training backend for tabular data.

    Uses LGBMClassifier/LGBMRegressor with native categorical feature
    support.
    """

    extra_name = "lightgbm"
    priority = 20

    @property
    def name(self) -> str:
        return "lightgbm"

    @property
    def supported_tasks(self) -> list[str]:
        return ["tabular/classification", "tabular/regression"]

    def check_requirements(self) -> bool:
        return all(
            importlib.util.find_spec(pkg) is not None for pkg in ("lightgbm", "pandas", "numpy")
        )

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
        """Train a LightGBM model on tabular data."""
        callbacks = callbacks or []
        run_id = run_id or uuid.uuid4().hex[:8]
        start_time = time.time()

        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise BackendError(
                f"Missing required package: {exc}. Install with: pip install 'forgeml[lightgbm]'"
            ) from exc

        tabular_cfg = config.tabular
        if tabular_cfg is None:
            raise BackendError("TabularConfig is required for lightgbm backend.")

        problem_type = tabular_cfg.problem_type
        output_dir = Path(config.output.dir) / run_id
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            for cb in callbacks:
                cb.on_train_begin(config=config, run_id=run_id)

            X_train = dataset["X_train"]  # noqa: N806
            y_train = dataset["y_train"]

            lgb_params: dict[str, Any] = {
                "n_estimators": config.training.epochs,
                "learning_rate": config.training.learning_rate,
                "random_state": config.training.seed,
                "n_jobs": -1,
                "verbose": -1 if quiet else 0,
            }

            # Handle categorical features
            cat_cols = tabular_cfg.categorical_columns
            if cat_cols:
                feature_names = dataset.get("feature_names", [])
                cat_indices = [feature_names.index(c) for c in cat_cols if c in feature_names]
                if cat_indices:
                    lgb_params["categorical_feature"] = cat_indices

            if problem_type == "classification":
                model = lgb.LGBMClassifier(**lgb_params)
            elif problem_type == "regression":
                model = lgb.LGBMRegressor(**lgb_params)
            else:
                raise BackendError(f"Unsupported problem type '{problem_type}' for lightgbm.")

            # Fit with optional eval set
            fit_kwargs: dict[str, Any] = {}
            X_val = dataset.get("X_val")  # noqa: N806
            y_val = dataset.get("y_val")
            if X_val is not None and y_val is not None:
                fit_kwargs["eval_set"] = [(X_val, y_val)]
                early_patience = config.training.early_stopping_patience
                if early_patience:
                    fit_kwargs["callbacks"] = [
                        lgb.early_stopping(early_patience, verbose=not quiet)
                    ]

            model.fit(X_train, y_train, **fit_kwargs)

            # Save model
            model_save_path = str(output_dir / "model.txt")
            model.booster_.save_model(model_save_path)

            # Also save with joblib for full sklearn API compatibility
            import joblib

            joblib_path = str(output_dir / "model.joblib")
            joblib.dump(model, joblib_path)

            # Save metadata
            feature_names = dataset.get("feature_names", [])
            meta_path = output_dir / "model_meta.json"
            meta_path.write_text(
                json.dumps(
                    {
                        "algorithm": "lightgbm",
                        "problem_type": problem_type,
                        "feature_names": feature_names,
                        "target_name": dataset.get("target_name", "target"),
                    }
                ),
                encoding="utf-8",
            )

            duration = time.time() - start_time
            scoring = "accuracy" if problem_type == "classification" else "r2"
            metrics: dict[str, float] = {}

            train_score = model.score(X_train, y_train)
            metrics[f"train_{scoring}"] = float(train_score)

            if X_val is not None and y_val is not None:
                val_score = model.score(X_val, y_val)
                metrics[f"val_{scoring}"] = float(val_score)

            X_test = dataset.get("X_test")  # noqa: N806
            y_test = dataset.get("y_test")
            if X_test is not None and y_test is not None:
                test_score = model.score(X_test, y_test)
                metrics[f"test_{scoring}"] = float(test_score)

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
            raise BackendError(f"LightGBM training failed: {exc}") from exc

    def predict(self, model_path: str, data: Any) -> Any:
        """Run inference with LightGBM model."""
        import joblib

        model_dir = Path(model_path).parent
        joblib_path = model_dir / "model.joblib"
        if joblib_path.exists():
            model = joblib.load(str(joblib_path))
            return model.predict(data)

        import lightgbm as lgb

        booster = lgb.Booster(model_file=model_path)
        return booster.predict(data)

    def feature_importance(self, model_path: str) -> dict[str, float]:
        """Extract feature importance from LightGBM model."""
        model_dir = Path(model_path).parent
        meta_path = model_dir / "model_meta.json"

        feature_names: list[str] = []
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            feature_names = meta.get("feature_names", [])

        joblib_path = model_dir / "model.joblib"
        if joblib_path.exists():
            import joblib

            model = joblib.load(str(joblib_path))
            if hasattr(model, "feature_importances_"):
                importance = model.feature_importances_
                if feature_names and len(feature_names) == len(importance):
                    return dict(zip(feature_names, [float(v) for v in importance]))
                return {f"feature_{i}": float(v) for i, v in enumerate(importance)}

        return {}

    def export_model(self, model_path: str, output_path: str, fmt: str = "txt") -> str:
        """Export LightGBM model."""
        import shutil

        shutil.copy2(model_path, output_path)
        return output_path

    def estimate_resources(self, config: ForgeConfig) -> dict[str, Any]:
        """LightGBM uses minimal resources."""
        return {
            "vram_mb": 0,
            "disk_mb": 100,
            "estimated_time_minutes": 0,
        }


# Self-register when imported
register_backend("lightgbm", LightGBMBackend)
