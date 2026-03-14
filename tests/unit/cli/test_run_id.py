"""Tests for --run-id validation."""

from __future__ import annotations

import click
import pytest

from forgeml.cli._run_id import validate_run_id


class TestValidateRunId:
    """Tests for run_id validation."""

    def test_valid_alphanumeric(self):
        validate_run_id("abc123")  # Should not raise

    def test_valid_with_hyphens(self):
        validate_run_id("my-run-id-123")  # Should not raise

    def test_valid_single_char(self):
        validate_run_id("a")  # Should not raise

    def test_valid_max_length(self):
        validate_run_id("a" * 64)  # Should not raise

    def test_valid_all_digits(self):
        validate_run_id("12345678")  # Should not raise

    def test_valid_uppercase(self):
        validate_run_id("MyRun-ABC")  # Should not raise

    def test_invalid_empty(self):
        with pytest.raises(click.exceptions.Exit):
            validate_run_id("")

    def test_invalid_too_long(self):
        with pytest.raises(click.exceptions.Exit):
            validate_run_id("a" * 65)

    def test_invalid_spaces(self):
        with pytest.raises(click.exceptions.Exit):
            validate_run_id("my run")

    def test_invalid_underscores(self):
        with pytest.raises(click.exceptions.Exit):
            validate_run_id("my_run")

    def test_invalid_dots(self):
        with pytest.raises(click.exceptions.Exit):
            validate_run_id("my.run")

    def test_invalid_slashes(self):
        with pytest.raises(click.exceptions.Exit):
            validate_run_id("../../etc/passwd")

    def test_invalid_path_traversal(self):
        with pytest.raises(click.exceptions.Exit):
            validate_run_id("..\\..\\windows\\system32")

    def test_invalid_special_chars(self):
        with pytest.raises(click.exceptions.Exit):
            validate_run_id("run;rm -rf /")

    def test_invalid_unicode(self):
        with pytest.raises(click.exceptions.Exit):
            validate_run_id("run\u00e9")

    def test_invalid_null_byte(self):
        with pytest.raises(click.exceptions.Exit):
            validate_run_id("run\x00id")
