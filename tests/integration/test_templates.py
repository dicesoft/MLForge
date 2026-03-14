"""Integration tests for template and sample YAML loading (Task #43)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from forgeml.config.models import ForgeConfig

# Locate the configs directories relative to the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
TEMPLATES_DIR = PROJECT_ROOT / "configs" / "templates"
SAMPLES_DIR = PROJECT_ROOT / "configs" / "samples"


def _get_yaml_files(directory: Path) -> list[Path]:
    """Get all YAML files from a directory."""
    if not directory.exists():
        return []
    return sorted(directory.glob("*.yaml"))


# Collect template and sample files for parametrize
_TEMPLATE_FILES = _get_yaml_files(TEMPLATES_DIR)
_SAMPLE_FILES = _get_yaml_files(SAMPLES_DIR)


class TestTemplateYAMLParsing:
    """Test that all template YAMLs parse into valid ForgeConfig."""

    @pytest.mark.parametrize(
        "yaml_path",
        _TEMPLATE_FILES,
        ids=[f.stem for f in _TEMPLATE_FILES],
    )
    def test_template_parses_to_valid_config(self, yaml_path: Path) -> None:
        """Each template YAML must parse and validate as a ForgeConfig."""
        content = yaml_path.read_text(encoding="utf-8")
        raw = yaml.safe_load(content)
        assert isinstance(raw, dict), f"Template {yaml_path.name} is not a YAML mapping"
        assert "task" in raw, f"Template {yaml_path.name} missing 'task' key"
        assert "model" in raw, f"Template {yaml_path.name} missing 'model' key"

        config = ForgeConfig(**raw)
        assert config.task.type
        assert config.model.name

    @pytest.mark.parametrize(
        "yaml_path",
        _TEMPLATE_FILES,
        ids=[f.stem for f in _TEMPLATE_FILES],
    )
    def test_template_has_header_comment(self, yaml_path: Path) -> None:
        """Templates should have a descriptive header comment."""
        content = yaml_path.read_text(encoding="utf-8")
        # First line should be a comment (convention for init menu display)
        assert content.startswith("#"), (
            f"Template {yaml_path.name} should start with a # comment header"
        )


class TestSampleYAMLParsing:
    """Test that all sample YAMLs parse into valid ForgeConfig."""

    @pytest.mark.parametrize(
        "yaml_path",
        _SAMPLE_FILES,
        ids=[f.stem for f in _SAMPLE_FILES],
    )
    def test_sample_parses_to_valid_config(self, yaml_path: Path) -> None:
        """Each sample YAML must parse and validate as a ForgeConfig."""
        content = yaml_path.read_text(encoding="utf-8")
        raw = yaml.safe_load(content)
        assert isinstance(raw, dict), f"Sample {yaml_path.name} is not a YAML mapping"
        assert "task" in raw, f"Sample {yaml_path.name} missing 'task' key"
        assert "model" in raw, f"Sample {yaml_path.name} missing 'model' key"

        config = ForgeConfig(**raw)
        assert config.task.type
        assert config.model.name

    @pytest.mark.parametrize(
        "yaml_path",
        _SAMPLE_FILES,
        ids=[f.stem for f in _SAMPLE_FILES],
    )
    def test_sample_has_header_comment(self, yaml_path: Path) -> None:
        """Samples should have a descriptive header comment."""
        content = yaml_path.read_text(encoding="utf-8")
        assert content.startswith("#"), (
            f"Sample {yaml_path.name} should start with a # comment header"
        )


class TestPhase2SpecificTemplates:
    """Verify specific Phase 2a templates exist and have correct task types."""

    @pytest.mark.parametrize(
        "template_name,expected_task",
        [
            ("text-code", "text/code"),
            ("text-rlhf", "text/rlhf"),
            ("text-kto", "text/kto"),
            ("text-orpo", "text/orpo"),
            ("text-embedding", "text/embedding"),
        ],
    )
    def test_phase2_template_exists_and_correct(
        self, template_name: str, expected_task: str
    ) -> None:
        yaml_path = TEMPLATES_DIR / f"{template_name}.yaml"
        assert yaml_path.exists(), f"Template {template_name}.yaml not found"
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        config = ForgeConfig(**raw)
        assert config.task.type == expected_task

    @pytest.mark.parametrize(
        "sample_name,expected_task",
        [
            ("qwen-coder-code", "text/code"),
            ("bge-embedding", "text/embedding"),
        ],
    )
    def test_phase2_sample_exists_and_correct(self, sample_name: str, expected_task: str) -> None:
        yaml_path = SAMPLES_DIR / f"{sample_name}.yaml"
        assert yaml_path.exists(), f"Sample {sample_name}.yaml not found"
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        config = ForgeConfig(**raw)
        assert config.task.type == expected_task


# ---------------------------------------------------------------------------
# Phase 2b Vision template and sample tests (Task #64)
# ---------------------------------------------------------------------------


class TestPhase2bVisionTemplates:
    """Verify specific Phase 2b vision templates exist and have correct task types."""

    @pytest.mark.parametrize(
        "template_name,expected_task",
        [
            ("vision-classification", "vision/classification"),
            ("vision-object-detection", "vision/object_detection"),
            ("vision-generation", "vision/generation"),
        ],
    )
    def test_vision_template_exists_and_correct(
        self, template_name: str, expected_task: str
    ) -> None:
        yaml_path = TEMPLATES_DIR / f"{template_name}.yaml"
        assert yaml_path.exists(), f"Template {template_name}.yaml not found"
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        config = ForgeConfig(**raw)
        assert config.task.type == expected_task

    @pytest.mark.parametrize(
        "template_name",
        ["vision-classification", "vision-object-detection", "vision-generation"],
    )
    def test_vision_template_has_header_comment(self, template_name: str) -> None:
        yaml_path = TEMPLATES_DIR / f"{template_name}.yaml"
        content = yaml_path.read_text(encoding="utf-8")
        assert content.startswith("#"), (
            f"Template {template_name}.yaml should start with a # comment header"
        )

    @pytest.mark.parametrize(
        "template_name",
        ["vision-classification", "vision-object-detection", "vision-generation"],
    )
    def test_vision_template_has_model_name(self, template_name: str) -> None:
        yaml_path = TEMPLATES_DIR / f"{template_name}.yaml"
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        config = ForgeConfig(**raw)
        assert config.model.name, f"Template {template_name} missing model.name"


class TestPhase2bVisionSamples:
    """Verify specific Phase 2b vision samples exist and have correct task types."""

    @pytest.mark.parametrize(
        "sample_name,expected_task",
        [
            ("vit-imagenet", "vision/classification"),
            ("yolov8-detection", "vision/object_detection"),
            ("sdxl-lora", "vision/generation"),
        ],
    )
    def test_vision_sample_exists_and_correct(self, sample_name: str, expected_task: str) -> None:
        yaml_path = SAMPLES_DIR / f"{sample_name}.yaml"
        assert yaml_path.exists(), f"Sample {sample_name}.yaml not found"
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        config = ForgeConfig(**raw)
        assert config.task.type == expected_task

    @pytest.mark.parametrize(
        "sample_name",
        ["vit-imagenet", "yolov8-detection", "sdxl-lora"],
    )
    def test_vision_sample_has_header_comment(self, sample_name: str) -> None:
        yaml_path = SAMPLES_DIR / f"{sample_name}.yaml"
        content = yaml_path.read_text(encoding="utf-8")
        assert content.startswith("#"), (
            f"Sample {sample_name}.yaml should start with a # comment header"
        )
