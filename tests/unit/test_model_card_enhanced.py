"""Unit tests for Phase 4A.3 — enhanced model card generation."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

# ---------------------------------------------------------------------------
# Helper — create a mock config for a given modality
# ---------------------------------------------------------------------------


def _make_config(
    task_type: str = "text/chat",
    model_name: str = "my-base-model",
    **overrides: object,
) -> MagicMock:
    """Create a minimal mock ForgeConfig."""
    cfg = MagicMock()
    cfg.model.name = model_name
    cfg.task.type = task_type
    cfg.backend = overrides.get("backend", "auto")
    cfg.training.epochs = overrides.get("epochs", 3)
    cfg.training.batch_size = overrides.get("batch_size", 4)
    cfg.training.learning_rate = overrides.get("learning_rate", 2e-4)
    cfg.training.max_seq_length = overrides.get("max_seq_length", 2048)
    cfg.training.max_target_length = overrides.get("max_target_length", None)
    cfg.training.image_size = overrides.get("image_size", None)
    cfg.lora.rank = overrides.get("lora_rank", 16)
    cfg.model.quantization = overrides.get("quantization", None)
    cfg.dataset.path = overrides.get("dataset_path", None)
    cfg.dataset.name = overrides.get("dataset_name", "test-dataset")
    cfg.dataset.format = overrides.get("dataset_format", "chatml")
    cfg.dataset.split = overrides.get("dataset_split", "train")

    # Modality-specific sub-configs
    cfg.audio = overrides.get("audio_config", None)
    cfg.tabular = overrides.get("tabular_config", None)
    cfg.multimodal = overrides.get("multimodal_config", None)
    return cfg


# ---------------------------------------------------------------------------
# Per-modality usage snippets
# ---------------------------------------------------------------------------


class TestUsageSnippets:
    """Verify per-modality 'How to Use' code snippets."""

    def test_text_modality_snippet(self) -> None:
        from forgeml.publishing.model_card import generate_model_card

        cfg = _make_config(task_type="text/chat")
        card = generate_model_card(cfg, repo_id="user/my-llm")
        assert "AutoModelForCausalLM" in card
        assert "user/my-llm" in card
        assert "max_new_tokens" in card

    def test_vision_modality_snippet(self) -> None:
        from forgeml.publishing.model_card import generate_model_card

        cfg = _make_config(task_type="vision/classification")
        card = generate_model_card(cfg, repo_id="user/my-vision")
        assert "AutoModelForImageClassification" in card
        assert "PIL" in card

    def test_audio_modality_snippet(self) -> None:
        from forgeml.publishing.model_card import generate_model_card

        cfg = _make_config(task_type="audio/asr")
        card = generate_model_card(cfg, repo_id="user/my-audio")
        assert "automatic-speech-recognition" in card
        assert "pipeline" in card

    def test_multimodal_modality_snippet(self) -> None:
        from forgeml.publishing.model_card import generate_model_card

        cfg = _make_config(task_type="multimodal/vlm")
        card = generate_model_card(cfg, repo_id="user/my-vlm")
        assert "AutoModelForVision2Seq" in card
        assert "Describe this image" in card

    def test_tabular_modality_snippet(self) -> None:
        from forgeml.publishing.model_card import generate_model_card

        cfg = _make_config(task_type="tabular/classification")
        card = generate_model_card(cfg, repo_id="user/my-ml")
        assert "joblib" in card

    def test_unknown_modality_fallback(self) -> None:
        from forgeml.publishing.model_card import generate_model_card

        cfg = _make_config(task_type="unknown/task")
        card = generate_model_card(cfg, repo_id="user/model")
        assert "AutoModelForCausalLM" in card  # default fallback


# ---------------------------------------------------------------------------
# Per-modality extra training rows
# ---------------------------------------------------------------------------


class TestExtraTrainingRows:
    """Verify modality-specific extra training rows in the table."""

    def test_audio_rows(self) -> None:
        from forgeml.publishing.model_card import generate_model_card

        audio_cfg = MagicMock()
        audio_cfg.sample_rate = 16000
        audio_cfg.language = "en"
        cfg = _make_config(task_type="audio/asr", audio_config=audio_cfg)
        card = generate_model_card(cfg)
        assert "Sample Rate" in card
        assert "16000" in card
        assert "Language" in card

    def test_vision_image_size_row(self) -> None:
        from forgeml.publishing.model_card import generate_model_card

        cfg = _make_config(task_type="vision/classification", image_size=224)
        card = generate_model_card(cfg)
        assert "Image Size" in card
        assert "224" in card

    def test_tabular_rows(self) -> None:
        from forgeml.publishing.model_card import generate_model_card

        tab_cfg = MagicMock()
        tab_cfg.algorithm = "xgboost"
        tab_cfg.problem_type = "regression"
        cfg = _make_config(task_type="tabular/regression", tabular_config=tab_cfg)
        card = generate_model_card(cfg)
        assert "Algorithm" in card
        assert "xgboost" in card
        assert "Problem Type" in card
        assert "regression" in card

    def test_multimodal_rows(self) -> None:
        from forgeml.publishing.model_card import generate_model_card

        mm_cfg = MagicMock()
        mm_cfg.image_size = 336
        mm_cfg.freeze_vision_tower = True
        cfg = _make_config(task_type="multimodal/vlm", multimodal_config=mm_cfg)
        card = generate_model_card(cfg)
        assert "Image Size" in card
        assert "336" in card
        assert "Vision Tower" in card
        assert "frozen" in card

    def test_max_target_length_row(self) -> None:
        from forgeml.publishing.model_card import generate_model_card

        cfg = _make_config(task_type="text/summarization", max_target_length=256)
        card = generate_model_card(cfg)
        assert "Max Target Length" in card
        assert "256" in card

    def test_no_extra_rows_for_basic_text(self) -> None:
        from forgeml.publishing.model_card import generate_model_card

        cfg = _make_config(task_type="text/chat")
        card = generate_model_card(cfg)
        assert "Sample Rate" not in card
        assert "Algorithm" not in card


# ---------------------------------------------------------------------------
# Hardware auto-detection
# ---------------------------------------------------------------------------


class TestHardwareDetection:
    """Verify hardware info auto-detection."""

    def test_detect_hardware_info_success(self) -> None:
        from forgeml.publishing.model_card import detect_hardware_info

        mock_hw = MagicMock()
        mock_hw.cpu_name = "AMD Ryzen 9 5950X"
        mock_hw.ram_total_mb = 65536
        mock_gpu = MagicMock()
        mock_gpu.name = "NVIDIA RTX 4090"
        mock_gpu.vram_total_mb = 24576
        mock_hw.gpus = [mock_gpu]

        with patch(
            "forgeml.hardware.detection.detect_hardware",
            return_value=mock_hw,
        ):
            info = detect_hardware_info()
            assert info["cpu"] == "AMD Ryzen 9 5950X"
            assert info["ram_mb"] == 65536
            assert info["gpu"] == "NVIDIA RTX 4090"
            assert info["vram_mb"] == 24576

    def test_detect_hardware_info_no_gpu(self) -> None:
        from forgeml.publishing.model_card import detect_hardware_info

        mock_hw = MagicMock()
        mock_hw.cpu_name = "Intel Core i7"
        mock_hw.ram_total_mb = 32768
        mock_hw.gpus = []

        with patch(
            "forgeml.hardware.detection.detect_hardware",
            return_value=mock_hw,
        ):
            info = detect_hardware_info()
            assert info["cpu"] == "Intel Core i7"
            assert "gpu" not in info

    def test_detect_hardware_info_failure(self) -> None:
        from forgeml.publishing.model_card import detect_hardware_info

        with patch(
            "forgeml.hardware.detection.detect_hardware",
            side_effect=ImportError("no psutil"),
        ):
            info = detect_hardware_info()
            assert info == {}

    def test_hardware_section_includes_cpu_ram(self) -> None:
        from forgeml.publishing.model_card import generate_model_card

        cfg = _make_config()
        hw = {"cpu": "AMD Ryzen 9", "ram_mb": 65536, "gpu": "RTX 4090", "vram_mb": 24576}
        card = generate_model_card(cfg, hardware_info=hw)
        assert "AMD Ryzen 9" in card
        assert "65,536" in card  # comma-formatted
        assert "RTX 4090" in card

    def test_hardware_section_training_time(self) -> None:
        from forgeml.publishing.model_card import generate_model_card

        cfg = _make_config()
        hw = {"duration_seconds": 7200.0}
        card = generate_model_card(cfg, hardware_info=hw)
        assert "120.0 minutes" in card


# ---------------------------------------------------------------------------
# generate_model_card_from_result
# ---------------------------------------------------------------------------


class TestGenerateFromResult:
    """Verify the convenience wrapper that reads TrainResult."""

    def test_metrics_from_train_result(self) -> None:
        from forgeml.publishing.model_card import generate_model_card_from_result

        cfg = _make_config()
        result = MagicMock()
        result.metrics = {"train_loss": 0.1234, "train_steps": 500.0}
        result.baseline_metrics = {"eval_loss": 0.9876}
        result.duration_seconds = 3600.0

        with patch("forgeml.publishing.model_card.detect_hardware_info", return_value={}):
            card = generate_model_card_from_result(cfg, result)
            assert "0.1234" in card
            assert "baseline_eval_loss" in card
            assert "0.9876" in card
            assert "60.0 minutes" in card

    def test_no_baseline_metrics(self) -> None:
        from forgeml.publishing.model_card import generate_model_card_from_result

        cfg = _make_config()
        result = MagicMock()
        result.metrics = {"train_loss": 0.5}
        result.baseline_metrics = {}
        result.duration_seconds = 0.0

        with patch("forgeml.publishing.model_card.detect_hardware_info", return_value={}):
            card = generate_model_card_from_result(cfg, result, auto_hardware=False)
            assert "0.5000" in card
            assert "baseline" not in card.lower()

    def test_auto_hardware_flag(self) -> None:
        from forgeml.publishing.model_card import generate_model_card_from_result

        cfg = _make_config()
        result = MagicMock()
        result.metrics = {}
        result.baseline_metrics = {}
        result.duration_seconds = 0.0

        mock_detect = MagicMock(return_value={"gpu": "RTX 4090"})
        with patch("forgeml.publishing.model_card.detect_hardware_info", mock_detect):
            card = generate_model_card_from_result(cfg, result, auto_hardware=True)
            mock_detect.assert_called_once()
            assert "RTX 4090" in card

    def test_auto_hardware_disabled(self) -> None:
        from forgeml.publishing.model_card import generate_model_card_from_result

        cfg = _make_config()
        result = MagicMock()
        result.metrics = {}
        result.baseline_metrics = {}
        result.duration_seconds = 0.0

        mock_detect = MagicMock(return_value={})
        with patch("forgeml.publishing.model_card.detect_hardware_info", mock_detect):
            generate_model_card_from_result(cfg, result, auto_hardware=False)
            mock_detect.assert_not_called()


# ---------------------------------------------------------------------------
# Backward compatibility with existing tests
# ---------------------------------------------------------------------------


class TestBackwardCompatibility:
    """Ensure existing generate_model_card still works as before."""

    def test_basic_card_still_works(self) -> None:
        from forgeml.publishing.model_card import generate_model_card

        cfg = _make_config()
        card = generate_model_card(cfg, repo_id="user/my-model")
        assert "ForgeML" in card
        assert "user/my-model" in card
        assert "text/chat" in card

    def test_metrics_still_work(self) -> None:
        from forgeml.publishing.model_card import generate_model_card

        cfg = _make_config()
        card = generate_model_card(cfg, metrics={"train_loss": 0.5432})
        assert "Training Metrics" in card
        assert "0.5432" in card

    def test_hardware_info_still_works(self) -> None:
        from forgeml.publishing.model_card import generate_model_card

        cfg = _make_config()
        card = generate_model_card(
            cfg, hardware_info={"gpu": "NVIDIA RTX 4090", "vram_mb": 24576}
        )
        assert "Hardware" in card
        assert "RTX 4090" in card

    def test_write_model_card(self, tmp_path: Path) -> None:
        from forgeml.publishing.model_card import write_model_card

        cfg = _make_config()
        readme_path = write_model_card(tmp_path, cfg, repo_id="user/model")
        assert readme_path.exists()
        assert readme_path.name == "README.md"
        content = readme_path.read_text(encoding="utf-8")
        assert "ForgeML" in content


# ---------------------------------------------------------------------------
# CLI command tests
# ---------------------------------------------------------------------------


class TestModelCardCLI:
    """Test the `forge publish modelcard` CLI command."""

    def test_modelcard_missing_model_dir(self) -> None:
        from typer.testing import CliRunner

        from forgeml.cli import app

        runner = CliRunner()
        result = runner.invoke(app, ["publish", "modelcard", "--model", "/nonexistent/path"])
        assert result.exit_code != 0

    def test_modelcard_no_config_found(self, tmp_path: Path) -> None:
        from typer.testing import CliRunner

        from forgeml.cli import app

        model_dir = tmp_path / "model"
        model_dir.mkdir()

        runner = CliRunner()
        result = runner.invoke(app, ["publish", "modelcard", "--model", str(model_dir)])
        assert result.exit_code != 0

    def test_modelcard_with_config(self, tmp_path: Path) -> None:
        import yaml
        from typer.testing import CliRunner

        from forgeml.cli import app

        model_dir = tmp_path / "model"
        model_dir.mkdir()

        cfg_data = {
            "task": {"type": "text/chat"},
            "model": {"name": "gpt2"},
            "dataset": {"name": "test-data", "format": "chatml"},
            "output": {"dir": str(model_dir)},
        }
        cfg_file = model_dir / "forge.yaml"
        cfg_file.write_text(yaml.dump(cfg_data), encoding="utf-8")

        runner = CliRunner()
        result = runner.invoke(app, ["publish", "modelcard", "--model", str(model_dir)])
        assert result.exit_code == 0

        readme = model_dir / "README.md"
        assert readme.exists()
        content = readme.read_text(encoding="utf-8")
        assert "ForgeML" in content
        assert "gpt2" in content
        assert "text/chat" in content

    def test_modelcard_custom_output(self, tmp_path: Path) -> None:
        import yaml
        from typer.testing import CliRunner

        from forgeml.cli import app

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        out_file = tmp_path / "custom" / "CARD.md"

        cfg_data = {
            "task": {"type": "vision/classification"},
            "model": {"name": "resnet50"},
            "dataset": {"name": "imagenet", "format": "image_folder"},
            "output": {"dir": str(model_dir)},
        }
        cfg_file = model_dir / "forge.yaml"
        cfg_file.write_text(yaml.dump(cfg_data), encoding="utf-8")

        runner = CliRunner()
        result = runner.invoke(
            app,
            [
                "publish",
                "modelcard",
                "--model",
                str(model_dir),
                "--output",
                str(out_file),
                "--no-auto-hardware",
            ],
        )
        assert result.exit_code == 0
        assert out_file.exists()
        content = out_file.read_text(encoding="utf-8")
        assert "AutoModelForImageClassification" in content

    def test_modelcard_with_explicit_config(self, tmp_path: Path) -> None:
        import yaml
        from typer.testing import CliRunner

        from forgeml.cli import app

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        cfg_dir = tmp_path / "configs"
        cfg_dir.mkdir()

        cfg_data = {
            "task": {"type": "audio/asr"},
            "model": {"name": "openai/whisper-small"},
            "dataset": {"name": "librispeech", "format": "speech"},
            "output": {"dir": str(model_dir)},
        }
        cfg_file = cfg_dir / "my-config.yaml"
        cfg_file.write_text(yaml.dump(cfg_data), encoding="utf-8")

        runner = CliRunner()
        result = runner.invoke(
            app,
            [
                "publish",
                "modelcard",
                "--model",
                str(model_dir),
                "--config",
                str(cfg_file),
                "--no-auto-hardware",
            ],
        )
        assert result.exit_code == 0
        readme = model_dir / "README.md"
        assert readme.exists()
        content = readme.read_text(encoding="utf-8")
        assert "automatic-speech-recognition" in content
