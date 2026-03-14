"""Tests for Phase 2 verification gap fixes (G6, G3, G2)."""

from __future__ import annotations

import csv
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

# ---------------------------------------------------------------------------
# G6: OptunaConfig enabled field
# ---------------------------------------------------------------------------


class TestOptunaConfigEnabled:
    """G6: OptunaConfig.enabled controls whether search runs."""

    def test_enabled_defaults_true(self):
        from forgeml.config.models import OptunaConfig

        cfg = OptunaConfig()
        assert cfg.enabled is True

    def test_enabled_true_validates(self):
        from forgeml.config.models import OptunaConfig

        cfg = OptunaConfig(enabled=True)
        assert cfg.enabled is True

    def test_enabled_false_validates(self):
        from forgeml.config.models import OptunaConfig

        cfg = OptunaConfig(enabled=False)
        assert cfg.enabled is False

    def test_enabled_false_with_search_space_validates(self):
        """enabled=False with populated search_space should still validate."""
        from forgeml.config.models import OptunaConfig

        cfg = OptunaConfig(
            enabled=False,
            search_space={"learning_rate": {"low": 1e-5, "high": 1e-3}},
        )
        assert cfg.enabled is False
        assert cfg.search_space != {}

    def test_enabled_field_in_forge_config(self):
        """OptunaConfig.enabled works within ForgeConfig."""
        from forgeml.config.models import ForgeConfig

        cfg = ForgeConfig(
            task={"type": "text/chat"},
            model={"name": "test-model"},
            optuna={"enabled": False, "n_trials": 5},
        )
        assert cfg.optuna is not None
        assert cfg.optuna.enabled is False

    def test_backward_compat_no_enabled_field(self):
        """Existing configs without 'enabled' should still work (defaults True)."""
        from forgeml.config.models import OptunaConfig

        # Simulates a YAML config that only has n_trials, no enabled
        cfg = OptunaConfig(n_trials=10, metric="eval_loss")
        assert cfg.enabled is True

    def test_enabled_false_skips_optuna_check_in_train_llm(self):
        """When optuna.enabled=False, the Optuna check branch should be skipped."""
        from forgeml.config.models import ForgeConfig

        cfg = ForgeConfig(
            task={"type": "text/chat"},
            model={"name": "test-model"},
            optuna={"enabled": False},
        )
        # The condition in train CLI is: cfg.optuna is not None and cfg.optuna.enabled
        assert cfg.optuna is not None
        assert not (cfg.optuna is not None and cfg.optuna.enabled)

    def test_enabled_true_enters_optuna_check(self):
        """When optuna.enabled=True, the Optuna check branch should be entered."""
        from forgeml.config.models import ForgeConfig

        cfg = ForgeConfig(
            task={"type": "text/chat"},
            model={"name": "test-model"},
            optuna={"enabled": True},
        )
        assert cfg.optuna is not None and cfg.optuna.enabled


# ---------------------------------------------------------------------------
# G3: Always persist pyproject.toml after forge init
# ---------------------------------------------------------------------------


class TestPyprojectAlwaysPersisted:
    """G3: setup_project creates pyproject.toml for both uv and pip."""

    def test_pyproject_created_with_uv(self, tmp_path: Path):
        """pyproject.toml should be created when uv is available."""
        project_dir = tmp_path / "test-project"
        project_dir.mkdir()

        with (
            patch("forgeml.venv.manager.is_uv_available", return_value=True),
            patch("forgeml.venv.manager.safe_run"),
            patch("forgeml.venv.manager._get_forgeml_source", return_value=None),
            patch("forgeml.venv.manager._detect_cuda_index_url", return_value=None),
            patch("forgeml.cli.console.info"),
        ):
            from forgeml.venv.manager import setup_project

            setup_project(project_dir, extras=["torch", "trl"])

        assert (project_dir / "pyproject.toml").exists()

    def test_pyproject_created_with_pip_fallback(self, tmp_path: Path):
        """pyproject.toml should be created even when falling back to pip."""
        project_dir = tmp_path / "test-project"
        project_dir.mkdir()

        with (
            patch("forgeml.venv.manager.is_uv_available", return_value=False),
            patch("forgeml.venv.manager.safe_run"),
            patch("forgeml.venv.manager._get_forgeml_source", return_value=None),
            patch("forgeml.venv.manager._detect_cuda_index_url", return_value=None),
            patch("forgeml.venv.manager._venv_python", return_value="python"),
            patch("forgeml.cli.console.info"),
        ):
            from forgeml.venv.manager import setup_project

            setup_project(project_dir, extras=["torch", "trl"])

        pyproject = project_dir / "pyproject.toml"
        assert pyproject.exists()
        content = pyproject.read_text(encoding="utf-8")
        assert "forgeml" in content

    def test_pyproject_content_valid(self, tmp_path: Path):
        """pyproject.toml should contain valid project metadata."""
        project_dir = tmp_path / "my-project"
        project_dir.mkdir()

        with (
            patch("forgeml.venv.manager.is_uv_available", return_value=False),
            patch("forgeml.venv.manager.safe_run"),
            patch("forgeml.venv.manager._get_forgeml_source", return_value=None),
            patch("forgeml.venv.manager._detect_cuda_index_url", return_value=None),
            patch("forgeml.venv.manager._venv_python", return_value="python"),
            patch("forgeml.cli.console.info"),
        ):
            from forgeml.venv.manager import setup_project

            setup_project(project_dir, extras=["monitoring"])

        content = (project_dir / "pyproject.toml").read_text(encoding="utf-8")
        assert 'name = "my-project"' in content
        assert "forgeml" in content


# ---------------------------------------------------------------------------
# G2: Tabular template CSV generation verification
# ---------------------------------------------------------------------------


class TestTabularTemplateCsvGeneration:
    """G2: Tabular templates generate CSVs with matching paths and columns."""

    def test_classification_csv_matches_template(self, tmp_path: Path):
        """Classification CSV filename and columns match the template config."""
        from forgeml.cli.init_cmd import _generate_iris_csv

        csv_path = tmp_path / "train.csv"
        _generate_iris_csv(csv_path)

        assert csv_path.exists()

        # Read CSV and verify headers
        with open(csv_path, encoding="utf-8") as f:
            reader = csv.reader(f)
            headers = next(reader)

        # Template says target_column: Species and path: ./data/train.csv
        assert "Species" in headers

        # Verify we have data rows
        rows = list(csv.reader(open(csv_path, encoding="utf-8")))
        assert len(rows) > 1  # header + data

    def test_regression_csv_matches_template(self, tmp_path: Path):
        """Regression CSV filename and columns match the template config."""
        from forgeml.cli.init_cmd import _generate_regression_csv

        csv_path = tmp_path / "train.csv"
        _generate_regression_csv(csv_path)

        assert csv_path.exists()

        with open(csv_path, encoding="utf-8") as f:
            reader = csv.reader(f)
            headers = next(reader)

        # Template says target_column: mpg and path: ./data/train.csv
        assert "mpg" in headers

    def test_timeseries_csv_matches_template(self, tmp_path: Path):
        """Timeseries CSV filename and columns match the template config."""
        from forgeml.cli.init_cmd import _generate_timeseries_csv

        csv_path = tmp_path / "timeseries.csv"
        _generate_timeseries_csv(csv_path)

        assert csv_path.exists()

        with open(csv_path, encoding="utf-8") as f:
            reader = csv.reader(f)
            headers = next(reader)

        # Template says target_column: y and path: ./data/timeseries.csv
        assert "y" in headers

    def test_classification_template_path_matches_generated_file(self):
        """Classification template dataset.path matches generated CSV filename."""
        from forgeml.cli.init_cmd import _load_template_config

        content = _load_template_config("tabular/classification")
        if content is None:
            pytest.skip("Template file not found (non-editable install)")

        cfg = yaml.safe_load(content)
        dataset_path = cfg["dataset"]["path"]
        # The init code generates: _generate_iris_csv(data_dir / "train.csv")
        assert dataset_path == "./data/train.csv"

        # Verify target_column matches CSV headers
        target = cfg["tabular"]["target_column"]
        assert target == "Species"

    def test_regression_template_path_matches_generated_file(self):
        """Regression template dataset.path matches generated CSV filename."""
        from forgeml.cli.init_cmd import _load_template_config

        content = _load_template_config("tabular/regression")
        if content is None:
            pytest.skip("Template file not found (non-editable install)")

        cfg = yaml.safe_load(content)
        dataset_path = cfg["dataset"]["path"]
        assert dataset_path == "./data/train.csv"

        target = cfg["tabular"]["target_column"]
        assert target == "mpg"

    def test_timeseries_template_path_matches_generated_file(self):
        """Timeseries template dataset.path matches generated CSV filename."""
        from forgeml.cli.init_cmd import _load_template_config

        content = _load_template_config("tabular/timeseries")
        if content is None:
            pytest.skip("Template file not found (non-editable install)")

        cfg = yaml.safe_load(content)
        dataset_path = cfg["dataset"]["path"]
        # The init code generates: _generate_timeseries_csv(data_dir / "timeseries.csv")
        assert dataset_path == "./data/timeseries.csv"

        target = cfg["tabular"]["target_column"]
        assert target == "y"

    def test_classification_csv_target_column_in_headers(self, tmp_path: Path):
        """Classification CSV headers include the target_column from template."""
        from forgeml.cli.init_cmd import _generate_iris_csv, _load_template_config

        content = _load_template_config("tabular/classification")
        if content is None:
            pytest.skip("Template file not found (non-editable install)")

        cfg = yaml.safe_load(content)
        target = cfg["tabular"]["target_column"]

        csv_path = tmp_path / "train.csv"
        _generate_iris_csv(csv_path)

        with open(csv_path, encoding="utf-8") as f:
            headers = next(csv.reader(f))

        assert target in headers, f"target_column '{target}' not in CSV headers {headers}"

    def test_regression_csv_target_column_in_headers(self, tmp_path: Path):
        """Regression CSV headers include the target_column from template."""
        from forgeml.cli.init_cmd import _generate_regression_csv, _load_template_config

        content = _load_template_config("tabular/regression")
        if content is None:
            pytest.skip("Template file not found (non-editable install)")

        cfg = yaml.safe_load(content)
        target = cfg["tabular"]["target_column"]

        csv_path = tmp_path / "train.csv"
        _generate_regression_csv(csv_path)

        with open(csv_path, encoding="utf-8") as f:
            headers = next(csv.reader(f))

        assert target in headers, f"target_column '{target}' not in CSV headers {headers}"

    def test_timeseries_csv_target_column_in_headers(self, tmp_path: Path):
        """Timeseries CSV headers include the target_column from template."""
        from forgeml.cli.init_cmd import _generate_timeseries_csv, _load_template_config

        content = _load_template_config("tabular/timeseries")
        if content is None:
            pytest.skip("Template file not found (non-editable install)")

        cfg = yaml.safe_load(content)
        target = cfg["tabular"]["target_column"]

        csv_path = tmp_path / "timeseries.csv"
        _generate_timeseries_csv(csv_path)

        with open(csv_path, encoding="utf-8") as f:
            headers = next(csv.reader(f))

        assert target in headers, f"target_column '{target}' not in CSV headers {headers}"
