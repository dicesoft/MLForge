"""Tests for ForgeML CLI (Typer)."""

from typer.testing import CliRunner

from forgeml.cli import app

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "forgeml" in result.output


def test_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "ForgeML" in result.output
