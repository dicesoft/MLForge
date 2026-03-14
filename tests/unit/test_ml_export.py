"""Unit tests for Phase 3b ONNX export and ML evaluation."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# ML Evaluation tests
# ---------------------------------------------------------------------------


sklearn = pytest.importorskip("sklearn", reason="scikit-learn not installed")


class TestClassificationEvaluation:
    """Tests for classification evaluation metrics."""

    def test_perfect_classification(self) -> None:
        from forgeml.evaluation.ml_eval import evaluate_classification

        y_true = [0, 1, 0, 1, 0]
        y_pred = [0, 1, 0, 1, 0]

        metrics = evaluate_classification(y_true, y_pred)
        assert metrics["accuracy"] == 1.0
        assert metrics["precision"] == 1.0
        assert metrics["recall"] == 1.0
        assert metrics["f1"] == 1.0

    def test_imperfect_classification(self) -> None:
        from forgeml.evaluation.ml_eval import evaluate_classification

        y_true = [0, 1, 0, 1, 0]
        y_pred = [0, 0, 0, 1, 1]

        metrics = evaluate_classification(y_true, y_pred)
        assert 0.0 < metrics["accuracy"] < 1.0
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1" in metrics

    def test_all_wrong_classification(self) -> None:
        from forgeml.evaluation.ml_eval import evaluate_classification

        y_true = [0, 0, 0]
        y_pred = [1, 1, 1]

        metrics = evaluate_classification(y_true, y_pred)
        assert metrics["accuracy"] == 0.0


class TestRegressionEvaluation:
    """Tests for regression evaluation metrics."""

    def test_perfect_regression(self) -> None:
        from forgeml.evaluation.ml_eval import evaluate_regression

        y_true = [1.0, 2.0, 3.0, 4.0]
        y_pred = [1.0, 2.0, 3.0, 4.0]

        metrics = evaluate_regression(y_true, y_pred)
        assert metrics["rmse"] == 0.0
        assert metrics["mae"] == 0.0
        assert metrics["r2"] == 1.0
        assert metrics["mape"] == 0.0

    def test_imperfect_regression(self) -> None:
        from forgeml.evaluation.ml_eval import evaluate_regression

        y_true = [1.0, 2.0, 3.0, 4.0]
        y_pred = [1.1, 2.2, 2.8, 4.3]

        metrics = evaluate_regression(y_true, y_pred)
        assert metrics["rmse"] > 0.0
        assert metrics["mae"] > 0.0
        assert 0.0 < metrics["r2"] < 1.0
        assert metrics["mape"] > 0.0

    def test_regression_with_zeros(self) -> None:
        from forgeml.evaluation.ml_eval import evaluate_regression

        y_true = [0.0, 0.0, 0.0]
        y_pred = [0.1, 0.2, 0.3]

        metrics = evaluate_regression(y_true, y_pred)
        # MAPE should handle zero values gracefully
        assert "mape" in metrics


class TestConfusionMatrix:
    """Tests for confusion matrix generation."""

    def test_confusion_matrix_basic(self) -> None:
        from forgeml.evaluation.ml_eval import confusion_matrix_report

        y_true = [0, 1, 0, 1]
        y_pred = [0, 1, 0, 0]

        result = confusion_matrix_report(y_true, y_pred)
        assert "matrix" in result
        assert "labels" in result
        assert "report" in result
        assert isinstance(result["matrix"], list)
        assert isinstance(result["report"], str)


class TestCrossValidationSummary:
    """Tests for cross-validation score summary."""

    def test_cv_summary(self) -> None:
        from forgeml.evaluation.ml_eval import cross_validation_summary

        scores = [0.8, 0.85, 0.9, 0.82, 0.88]
        result = cross_validation_summary(scores)

        assert "cv_mean" in result
        assert "cv_std" in result
        assert "cv_min" in result
        assert "cv_max" in result
        assert result["cv_min"] == 0.8
        assert result["cv_max"] == 0.9
        assert 0.8 < result["cv_mean"] < 0.9


# ---------------------------------------------------------------------------
# ONNX export module existence tests (no heavy deps required)
# ---------------------------------------------------------------------------


class TestMLOnnxExportModuleImport:
    """Tests that the ONNX export module is importable."""

    def test_import_module(self) -> None:
        from forgeml.export import ml_onnx_export

        assert hasattr(ml_onnx_export, "export_sklearn_to_onnx")
        assert hasattr(ml_onnx_export, "export_xgboost_to_onnx")
        assert hasattr(ml_onnx_export, "export_lightgbm_to_onnx")
        assert hasattr(ml_onnx_export, "export_catboost_to_onnx")

    def test_sklearn_onnx_missing_model(self) -> None:
        from forgeml.exceptions import ExportError
        from forgeml.export.ml_onnx_export import export_sklearn_to_onnx

        with pytest.raises(ExportError):
            export_sklearn_to_onnx(
                model_path="/nonexistent/model.joblib",
                output_path="/nonexistent/output.onnx",
                n_features=5,
            )

    def test_xgboost_onnx_missing_model(self) -> None:
        from forgeml.exceptions import ExportError
        from forgeml.export.ml_onnx_export import export_xgboost_to_onnx

        with pytest.raises(ExportError):
            export_xgboost_to_onnx(
                model_path="/nonexistent/model.json",
                output_path="/nonexistent/output.onnx",
                n_features=5,
            )


# ---------------------------------------------------------------------------
# VLMEvalKit module tests
# ---------------------------------------------------------------------------


class TestVLMEvalModuleImport:
    """Tests for VLMEvalKit integration module."""

    def test_import_module(self) -> None:
        from forgeml.evaluation import vlm_eval

        assert hasattr(vlm_eval, "VLMEvaluator")
        assert hasattr(vlm_eval, "VLMEvalResult")

    def test_evaluator_check_requirements(self) -> None:
        from forgeml.evaluation.vlm_eval import VLMEvaluator

        evaluator = VLMEvaluator()
        # Should return bool without error
        result = evaluator.check_requirements()
        assert isinstance(result, bool)
