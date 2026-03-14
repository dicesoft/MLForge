"""Tests for --set config override parsing."""

from __future__ import annotations

import pytest

from forgeml.config.loader import _coerce_value, _set_nested, parse_set_overrides
from forgeml.exceptions import ConfigError


class TestCoerceValue:
    """Tests for _coerce_value()."""

    def test_bool_true(self):
        assert _coerce_value("true") is True
        assert _coerce_value("True") is True
        assert _coerce_value("TRUE") is True

    def test_bool_false(self):
        assert _coerce_value("false") is False
        assert _coerce_value("False") is False

    def test_null_values(self):
        assert _coerce_value("null") is None
        assert _coerce_value("none") is None
        assert _coerce_value("None") is None
        assert _coerce_value("~") is None

    def test_int(self):
        assert _coerce_value("42") == 42
        assert _coerce_value("0") == 0
        assert _coerce_value("-1") == -1

    def test_float(self):
        assert _coerce_value("3.14") == 3.14
        assert _coerce_value("2e-4") == 2e-4
        assert _coerce_value("-0.5") == -0.5

    def test_comma_separated_list(self):
        assert _coerce_value("q_proj,v_proj") == ["q_proj", "v_proj"]
        assert _coerce_value("a, b, c") == ["a", "b", "c"]

    def test_string(self):
        assert _coerce_value("hello") == "hello"
        assert _coerce_value("unsloth/Llama-3.2-3B") == "unsloth/Llama-3.2-3B"

    def test_empty_string(self):
        assert _coerce_value("") == ""


class TestSetNested:
    """Tests for _set_nested()."""

    def test_single_key(self):
        d: dict = {}
        _set_nested(d, ["key"], 42)
        assert d == {"key": 42}

    def test_nested_keys(self):
        d: dict = {}
        _set_nested(d, ["a", "b", "c"], "val")
        assert d == {"a": {"b": {"c": "val"}}}

    def test_existing_dict(self):
        d: dict = {"a": {"existing": 1}}
        _set_nested(d, ["a", "new"], 2)
        assert d == {"a": {"existing": 1, "new": 2}}

    def test_overwrite_value(self):
        d: dict = {"a": {"b": 1}}
        _set_nested(d, ["a", "b"], 2)
        assert d == {"a": {"b": 2}}

    def test_overwrite_non_dict(self):
        d: dict = {"a": "string_value"}
        _set_nested(d, ["a", "b"], 1)
        assert d == {"a": {"b": 1}}


class TestParseSetOverrides:
    """Tests for parse_set_overrides()."""

    def test_simple_override(self):
        result = parse_set_overrides(["training.epochs=1"])
        assert result == {"training": {"epochs": 1}}

    def test_multiple_overrides(self):
        result = parse_set_overrides([
            "training.epochs=1",
            "dataset.max_samples=100",
        ])
        assert result == {
            "training": {"epochs": 1},
            "dataset": {"max_samples": 100},
        }

    def test_nested_override(self):
        result = parse_set_overrides(["lora.target_modules=q_proj,v_proj"])
        assert result == {"lora": {"target_modules": ["q_proj", "v_proj"]}}

    def test_model_name_with_slash(self):
        result = parse_set_overrides(["model.name=unsloth/Llama-3.2-3B"])
        assert result == {"model": {"name": "unsloth/Llama-3.2-3B"}}

    def test_value_with_equals(self):
        result = parse_set_overrides(["backend_config.key=a=b"])
        assert result == {"backend_config": {"key": "a=b"}}

    def test_bool_override(self):
        result = parse_set_overrides(["lora.enabled=true"])
        assert result == {"lora": {"enabled": True}}

    def test_null_override(self):
        result = parse_set_overrides(["model.quantization=null"])
        assert result == {"model": {"quantization": None}}

    def test_float_scientific(self):
        result = parse_set_overrides(["training.learning_rate=2e-4"])
        assert result == {"training": {"learning_rate": 2e-4}}

    def test_invalid_format_no_equals(self):
        with pytest.raises(ConfigError, match="Invalid --set format"):
            parse_set_overrides(["invalid_no_equals"])

    def test_empty_key(self):
        with pytest.raises(ConfigError, match="Key cannot be empty"):
            parse_set_overrides(["=value"])

    def test_empty_list(self):
        result = parse_set_overrides([])
        assert result == {}

    def test_top_level_key(self):
        result = parse_set_overrides(["backend=trl"])
        assert result == {"backend": "trl"}
