"""Unit tests for forge predict ml command."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

runner = CliRunner()


class TestPredictMl:
    """Tests for the predict_ml CLI command."""

    def test_predict_ml_missing_model(self) -> None:
        """Error when no model is specified."""
        from forgeml.cli.predict import predict_app

        result = runner.invoke(predict_app, ["ml", "data.csv"])
        assert result.exit_code != 0

    def test_predict_ml_nonexistent_path(self) -> None:
        """Error for a missing model path."""
        from forgeml.cli.predict import predict_app

        result = runner.invoke(
            predict_app,
            ["ml", "data.csv", "--model", "/nonexistent/path/model"],
        )
        assert result.exit_code != 0
        assert "does not exist" in result.output

    def test_predict_ml_missing_meta(self, tmp_path: Path) -> None:
        """Error when model directory has no model_meta.json."""
        from forgeml.cli.predict import predict_app

        model_dir = tmp_path / "model"
        model_dir.mkdir()

        # Create a dummy input file
        csv_file = tmp_path / "data.csv"
        csv_file.write_text("a,b,c\n1,2,3\n")

        result = runner.invoke(
            predict_app,
            ["ml", str(csv_file), "--model", str(model_dir)],
        )
        assert result.exit_code != 0
        assert "model_meta.json" in result.output

    def test_predict_ml_missing_input(self, tmp_path: Path) -> None:
        """Error when input CSV does not exist."""
        from forgeml.cli.predict import predict_app

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        meta = {
            "algorithm": "sklearn",
            "problem_type": "classification",
            "feature_names": ["a", "b"],
            "target_name": "target",
        }
        (model_dir / "model_meta.json").write_text(json.dumps(meta))
        (model_dir / "model.joblib").write_text("fake")

        result = runner.invoke(
            predict_app,
            ["ml", "/nonexistent/data.csv", "--model", str(model_dir)],
        )
        assert result.exit_code != 0
        assert "does not exist" in result.output

    def test_predict_ml_prophet_requires_periods_or_input(self, tmp_path: Path) -> None:
        """Prophet without --periods and no input errors with usage guidance."""
        from forgeml.cli.predict import predict_app

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        meta = {
            "algorithm": "prophet",
            "problem_type": "timeseries",
            "ds_column": "date",
            "y_column": "sales",
            "feature_names": ["date"],
            "target_name": "sales",
        }
        (model_dir / "model_meta.json").write_text(json.dumps(meta))
        (model_dir / "model.json").write_text("{}")

        result = runner.invoke(
            predict_app,
            ["ml", "--model", str(model_dir)],
        )
        assert result.exit_code != 0
        # Validation happens before model loading, so we should get the periods hint
        assert "periods" in result.output.lower() or "prophet" in result.output.lower()

    def test_predict_ml_missing_feature_columns(self, tmp_path: Path) -> None:
        """Error when input data lacks expected feature columns."""
        from forgeml.cli.predict import predict_app

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        meta = {
            "algorithm": "sklearn",
            "problem_type": "classification",
            "feature_names": ["feature_a", "feature_b", "feature_c"],
            "target_name": "target",
        }
        (model_dir / "model_meta.json").write_text(json.dumps(meta))
        (model_dir / "model.joblib").write_text("fake")

        csv_file = tmp_path / "data.csv"
        csv_file.write_text("feature_a,other_col\n1,2\n")

        result = runner.invoke(
            predict_app,
            ["ml", str(csv_file), "--model", str(model_dir)],
        )
        assert result.exit_code != 0
        assert "feature_b" in result.output
        assert "feature_c" in result.output

    @pytest.mark.parametrize(
        "algorithm",
        ["random_forest", "gradient_boosting", "svm", "logistic_regression", "knn"],
    )
    def test_predict_ml_sklearn_algorithm_names_accepted(
        self, tmp_path: Path, algorithm: str
    ) -> None:
        """sklearn algorithm names should pass validation (not hit 'Unsupported algorithm')."""
        from forgeml.cli.predict import predict_app

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        meta = {
            "algorithm": algorithm,
            "problem_type": "classification",
            "feature_names": ["a", "b"],
            "target_name": "target",
        }
        (model_dir / "model_meta.json").write_text(json.dumps(meta))
        # Create a fake model file so validation passes but loading fails at joblib
        (model_dir / "model.joblib").write_text("fake")

        csv_file = tmp_path / "data.csv"
        csv_file.write_text("a,b\n1,2\n")

        result = runner.invoke(
            predict_app,
            ["ml", str(csv_file), "--model", str(model_dir)],
        )
        # Should NOT fail with "Unsupported algorithm"
        assert "Unsupported algorithm" not in result.output

    def test_predict_ml_unsupported_algorithm(self, tmp_path: Path) -> None:
        """Error for an unsupported algorithm in model_meta.json."""
        from forgeml.cli.predict import predict_app

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        meta = {
            "algorithm": "unknown_algo",
            "problem_type": "classification",
            "feature_names": [],
            "target_name": "target",
        }
        (model_dir / "model_meta.json").write_text(json.dumps(meta))

        csv_file = tmp_path / "data.csv"
        csv_file.write_text("a,b\n1,2\n")

        result = runner.invoke(
            predict_app,
            ["ml", str(csv_file), "--model", str(model_dir)],
        )
        assert result.exit_code != 0
        assert "Unsupported algorithm" in result.output
