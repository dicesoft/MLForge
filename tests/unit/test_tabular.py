"""Unit tests for Phase 3b tabular/classical ML functionality."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from forgeml.config.models import TabularConfig
from forgeml.exceptions import ConfigError, DataPipelineError

# ---------------------------------------------------------------------------
# TabularConfig validation tests
# ---------------------------------------------------------------------------


class TestTabularConfigValidation:
    """Tests for TabularConfig Pydantic model."""

    def test_default_values(self) -> None:
        cfg = TabularConfig()
        assert cfg.target_column == "target"
        assert cfg.feature_columns is None
        assert cfg.categorical_columns is None
        assert cfg.algorithm == "random_forest"
        assert cfg.cv_folds == 5
        assert cfg.problem_type == "classification"
        assert cfg.missing_strategy == "mean"

    def test_custom_values(self) -> None:
        cfg = TabularConfig(
            target_column="label",
            feature_columns=["a", "b", "c"],
            categorical_columns=["a"],
            algorithm="xgboost",
            cv_folds=10,
            problem_type="regression",
            missing_strategy="median",
        )
        assert cfg.target_column == "label"
        assert cfg.feature_columns == ["a", "b", "c"]
        assert cfg.categorical_columns == ["a"]
        assert cfg.algorithm == "xgboost"
        assert cfg.cv_folds == 10
        assert cfg.problem_type == "regression"
        assert cfg.missing_strategy == "median"

    def test_invalid_cv_folds(self) -> None:
        with pytest.raises(ValueError, match="cv_folds must be positive"):
            TabularConfig(cv_folds=0)

    def test_invalid_problem_type(self) -> None:
        with pytest.raises(ValueError, match="problem_type must be one of"):
            TabularConfig(problem_type="invalid")

    def test_invalid_missing_strategy(self) -> None:
        with pytest.raises(ValueError, match="missing_strategy must be one of"):
            TabularConfig(missing_strategy="invalid")

    def test_extra_fields_forbidden(self) -> None:
        with pytest.raises(Exception):
            TabularConfig(unknown_field=True)


# ---------------------------------------------------------------------------
# TabularLoader tests
# ---------------------------------------------------------------------------


sklearn = pytest.importorskip("sklearn", reason="scikit-learn not installed")
pd = pytest.importorskip("pandas", reason="pandas not installed")


class TestTabularLoaderCSV:
    """Tests for TabularLoader CSV loading."""

    def test_load_csv_basic(self) -> None:
        import pandas as pd

        from forgeml.data.tabular_loader import TabularLoader

        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "data.csv"
            df = pd.DataFrame({
                "feature_a": [1.0, 2.0, 3.0, 4.0, 5.0],
                "feature_b": [10.0, 20.0, 30.0, 40.0, 50.0],
                "target": [0, 1, 0, 1, 0],
            })
            df.to_csv(str(csv_path), index=False)

            loader = TabularLoader()
            result = loader.load_tabular_data(
                path=str(csv_path),
                target_column="target",
                val_split=0.0,
                test_split=0.0,
            )

            assert result["X_train"].shape == (5, 2)
            assert len(result["y_train"]) == 5
            assert result["feature_names"] == ["feature_a", "feature_b"]
            assert result["target_name"] == "target"
            assert result["X_val"] is None
            assert result["X_test"] is None

    def test_load_csv_with_split(self) -> None:
        import pandas as pd

        from forgeml.data.tabular_loader import TabularLoader

        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "data.csv"
            df = pd.DataFrame({
                "a": list(range(100)),
                "b": list(range(100)),
                "target": [i % 2 for i in range(100)],
            })
            df.to_csv(str(csv_path), index=False)

            loader = TabularLoader()
            result = loader.load_tabular_data(
                path=str(csv_path),
                target_column="target",
                val_split=0.2,
                test_split=0.1,
            )

            assert result["X_val"] is not None
            assert result["X_test"] is not None
            total = (
                len(result["X_train"])
                + len(result["X_val"])
                + len(result["X_test"])
            )
            assert total == 100

    def test_missing_target_column(self) -> None:
        import pandas as pd

        from forgeml.data.tabular_loader import TabularLoader

        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "data.csv"
            df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
            df.to_csv(str(csv_path), index=False)

            loader = TabularLoader()
            with pytest.raises(ConfigError, match="Target column"):
                loader.load_tabular_data(
                    path=str(csv_path),
                    target_column="missing_col",
                    val_split=0.0,
                )

    def test_no_path_raises(self) -> None:
        from forgeml.data.tabular_loader import TabularLoader

        loader = TabularLoader()
        with pytest.raises(ConfigError, match="must specify"):
            loader.load_tabular_data()

    def test_missing_file_raises(self) -> None:
        from forgeml.data.tabular_loader import TabularLoader

        loader = TabularLoader()
        with pytest.raises(DataPipelineError, match="not found"):
            loader.load_tabular_data(path="/nonexistent/file.csv")


class TestTabularLoaderMissingValues:
    """Tests for TabularLoader missing value handling."""

    def test_mean_strategy(self) -> None:
        import pandas as pd

        from forgeml.data.tabular_loader import TabularLoader

        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "data.csv"
            df = pd.DataFrame({
                "a": [1.0, 2.0, None, 4.0],
                "target": [0, 1, 0, 1],
            })
            df.to_csv(str(csv_path), index=False)

            loader = TabularLoader()
            result = loader.load_tabular_data(
                path=str(csv_path),
                target_column="target",
                missing_strategy="mean",
                val_split=0.0,
            )

            # No NaN values in output
            assert not np.isnan(result["X_train"]).any()

    def test_drop_strategy(self) -> None:
        import pandas as pd

        from forgeml.data.tabular_loader import TabularLoader

        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "data.csv"
            df = pd.DataFrame({
                "a": [1.0, 2.0, None, 4.0],
                "target": [0, 1, 0, 1],
            })
            df.to_csv(str(csv_path), index=False)

            loader = TabularLoader()
            result = loader.load_tabular_data(
                path=str(csv_path),
                target_column="target",
                missing_strategy="drop",
                val_split=0.0,
            )

            # Row with NaN dropped
            assert len(result["X_train"]) == 3


class TestTabularLoaderParquet:
    """Tests for TabularLoader Parquet loading."""

    def test_load_parquet(self) -> None:
        import pandas as pd

        from forgeml.data.tabular_loader import TabularLoader

        with tempfile.TemporaryDirectory() as tmp_dir:
            pq_path = Path(tmp_dir) / "data.parquet"
            df = pd.DataFrame({
                "x": [1.0, 2.0, 3.0],
                "y": [4.0, 5.0, 6.0],
                "target": [0, 1, 0],
            })
            df.to_parquet(str(pq_path), index=False)

            loader = TabularLoader()
            result = loader.load_tabular_data(
                path=str(pq_path),
                target_column="target",
                val_split=0.0,
            )

            assert result["X_train"].shape == (3, 2)


# ---------------------------------------------------------------------------
# Task registration tests
# ---------------------------------------------------------------------------


class TestTabularTaskRegistration:
    """Tests for tabular task registrations."""

    def test_tabular_classification_registered(self) -> None:
        from forgeml.tasks import get_task

        info = get_task("tabular/classification")
        assert str(info.task_type) == "tabular/classification"
        assert info.default_backend == "sklearn"

    def test_tabular_regression_registered(self) -> None:
        from forgeml.tasks import get_task

        info = get_task("tabular/regression")
        assert str(info.task_type) == "tabular/regression"
        assert info.default_backend == "sklearn"

    def test_tabular_timeseries_registered(self) -> None:
        from forgeml.tasks import get_task

        info = get_task("tabular/timeseries")
        assert str(info.task_type) == "tabular/timeseries"
        assert info.default_backend == "prophet"


# ---------------------------------------------------------------------------
# Backend registration tests
# ---------------------------------------------------------------------------


class TestSklearnBackendRegistration:
    """Tests for sklearn backend registration."""

    def test_sklearn_registered(self) -> None:
        import forgeml.backends.sklearn_backend  # noqa: F401
        from forgeml.backends.registry import _REGISTRY

        assert "sklearn" in _REGISTRY

    def test_sklearn_supported_tasks(self) -> None:
        from forgeml.backends.sklearn_backend import SklearnBackend

        backend = SklearnBackend()
        assert "tabular/classification" in backend.supported_tasks
        assert "tabular/regression" in backend.supported_tasks

    def test_sklearn_is_tabular_backend(self) -> None:
        from forgeml.backends.base import TabularBackend
        from forgeml.backends.sklearn_backend import SklearnBackend

        backend = SklearnBackend()
        assert isinstance(backend, TabularBackend)


class TestXGBoostBackendRegistration:
    """Tests for XGBoost backend registration."""

    def test_xgboost_registered(self) -> None:
        import forgeml.backends.xgboost_backend  # noqa: F401
        from forgeml.backends.registry import _REGISTRY

        assert "xgboost" in _REGISTRY

    def test_xgboost_supported_tasks(self) -> None:
        from forgeml.backends.xgboost_backend import XGBoostBackend

        backend = XGBoostBackend()
        assert "tabular/classification" in backend.supported_tasks
        assert "tabular/regression" in backend.supported_tasks


class TestLightGBMBackendRegistration:
    """Tests for LightGBM backend registration."""

    def test_lightgbm_registered(self) -> None:
        import forgeml.backends.lightgbm_backend  # noqa: F401
        from forgeml.backends.registry import _REGISTRY

        assert "lightgbm" in _REGISTRY

    def test_lightgbm_supported_tasks(self) -> None:
        from forgeml.backends.lightgbm_backend import LightGBMBackend

        backend = LightGBMBackend()
        assert "tabular/classification" in backend.supported_tasks


class TestCatBoostBackendRegistration:
    """Tests for CatBoost backend registration."""

    def test_catboost_registered(self) -> None:
        import forgeml.backends.catboost_backend  # noqa: F401
        from forgeml.backends.registry import _REGISTRY

        assert "catboost" in _REGISTRY

    def test_catboost_supported_tasks(self) -> None:
        from forgeml.backends.catboost_backend import CatBoostBackend

        backend = CatBoostBackend()
        assert "tabular/classification" in backend.supported_tasks


class TestProphetBackendRegistration:
    """Tests for Prophet backend registration."""

    def test_prophet_registered(self) -> None:
        import forgeml.backends.prophet_backend  # noqa: F401
        from forgeml.backends.registry import _REGISTRY

        assert "prophet" in _REGISTRY

    def test_prophet_supported_tasks(self) -> None:
        from forgeml.backends.prophet_backend import ProphetBackend

        backend = ProphetBackend()
        assert "tabular/timeseries" in backend.supported_tasks


# ---------------------------------------------------------------------------
# CLI validation test
# ---------------------------------------------------------------------------


class TestTrainMLRejectsTextTask:
    """Tests that train_ml rejects non-tabular tasks."""

    def test_rejects_text_task(self) -> None:
        from typer.testing import CliRunner

        from forgeml.cli.app import create_app

        app = create_app()
        runner = CliRunner()

        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "forge.yaml"
            config_path.write_text(
                "task:\n  type: text/chat\n"
                "model:\n  name: test\n"
                "dataset:\n  path: ./data\n"
                "training:\n  epochs: 1\n  batch_size: 1\n"
                "  learning_rate: 1e-4\n  max_seq_length: 512\n"
                "output:\n  dir: ./output\n",
                encoding="utf-8",
            )
            result = runner.invoke(app, ["train", "ml", "--config", str(config_path)])
            assert result.exit_code != 0
