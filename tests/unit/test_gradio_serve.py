"""Unit tests for Gradio demo generator (Task 4B.4)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from forgeml.exceptions import ServingError
from forgeml.serving.gradio_demo import (
    _map_pipeline_tag,
    create_gradio_app,
    detect_task_type,
    launch_gradio_demo,
)

# ---------------------------------------------------------------------------
# Task auto-detection tests
# ---------------------------------------------------------------------------


class TestTaskDetection:
    """Test auto-detection of task type from model metadata."""

    def test_detect_from_model_meta_json(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        meta = {"task": "text/chat", "model_name": "test"}
        (model_dir / "model_meta.json").write_text(json.dumps(meta))

        result = detect_task_type(model_dir)
        assert result == "text/chat"

    def test_detect_from_model_meta_task_type_key(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        meta = {"task_type": "vision/classification"}
        (model_dir / "model_meta.json").write_text(json.dumps(meta))

        result = detect_task_type(model_dir)
        assert result == "vision/classification"

    def test_detect_from_config_pipeline_tag(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        config = {"pipeline_tag": "text-generation"}
        (model_dir / "config.json").write_text(json.dumps(config))

        result = detect_task_type(model_dir)
        assert result == "text/chat"

    def test_detect_from_config_architectures_causal(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        config = {"architectures": ["LlamaForCausalLM"]}
        (model_dir / "config.json").write_text(json.dumps(config))

        result = detect_task_type(model_dir)
        assert result == "text/chat"

    def test_detect_from_config_architectures_image_classification(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        config = {"architectures": ["ViTForImageClassification"]}
        (model_dir / "config.json").write_text(json.dumps(config))

        result = detect_task_type(model_dir)
        assert result == "vision/classification"

    def test_detect_from_config_whisper(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        config = {"model_type": "whisper", "architectures": []}
        (model_dir / "config.json").write_text(json.dumps(config))

        result = detect_task_type(model_dir)
        assert result == "audio/asr"

    def test_detect_returns_none_for_empty_dir(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()

        result = detect_task_type(model_dir)
        assert result is None

    def test_detect_returns_none_for_nonexistent_dir(self, tmp_path: Path) -> None:
        result = detect_task_type(tmp_path / "nonexistent")
        assert result is None

    def test_detect_model_meta_takes_priority(self, tmp_path: Path) -> None:
        """model_meta.json should take priority over config.json."""
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "model_meta.json").write_text(json.dumps({"task": "audio/asr"}))
        (model_dir / "config.json").write_text(json.dumps({"pipeline_tag": "text-generation"}))

        result = detect_task_type(model_dir)
        assert result == "audio/asr"

    def test_detect_gpt_model_type(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        config = {"model_type": "gpt2", "architectures": []}
        (model_dir / "config.json").write_text(json.dumps(config))

        result = detect_task_type(model_dir)
        assert result == "text/chat"


# ---------------------------------------------------------------------------
# Pipeline tag mapping tests
# ---------------------------------------------------------------------------


class TestPipelineTagMapping:
    """Test HuggingFace pipeline_tag to ForgeML task type mapping."""

    def test_text_generation(self) -> None:
        assert _map_pipeline_tag("text-generation") == "text/chat"

    def test_summarization(self) -> None:
        assert _map_pipeline_tag("summarization") == "text/summarization"

    def test_translation(self) -> None:
        assert _map_pipeline_tag("translation") == "text/translation"

    def test_question_answering(self) -> None:
        assert _map_pipeline_tag("question-answering") == "text/qa"

    def test_image_classification(self) -> None:
        assert _map_pipeline_tag("image-classification") == "vision/classification"

    def test_asr(self) -> None:
        assert _map_pipeline_tag("automatic-speech-recognition") == "audio/asr"

    def test_unknown_tag_returns_none(self) -> None:
        assert _map_pipeline_tag("unknown-task") is None


# ---------------------------------------------------------------------------
# App creation tests (mocked gradio)
# ---------------------------------------------------------------------------


class TestCreateGradioApp:
    """Test create_gradio_app with mocked gradio."""

    def test_create_chat_app(self, tmp_path: Path) -> None:
        mock_gr = MagicMock()
        mock_gr.ChatInterface.return_value = MagicMock()

        with patch.dict("sys.modules", {"gradio": mock_gr}):
            app = create_gradio_app(tmp_path, "text/chat")

        assert app is not None
        mock_gr.ChatInterface.assert_called_once()

    def test_create_text_app(self, tmp_path: Path) -> None:
        mock_gr = MagicMock()
        mock_gr.Interface.return_value = MagicMock()

        with patch.dict("sys.modules", {"gradio": mock_gr}):
            app = create_gradio_app(tmp_path, "text/summarization")

        assert app is not None
        mock_gr.Interface.assert_called_once()

    def test_create_vision_app(self, tmp_path: Path) -> None:
        mock_gr = MagicMock()
        mock_gr.Interface.return_value = MagicMock()

        with patch.dict("sys.modules", {"gradio": mock_gr}):
            app = create_gradio_app(tmp_path, "vision/classification")

        assert app is not None
        mock_gr.Interface.assert_called_once()
        # Verify Image input was used
        mock_gr.Image.assert_called()

    def test_create_audio_asr_app(self, tmp_path: Path) -> None:
        mock_gr = MagicMock()
        mock_gr.Interface.return_value = MagicMock()

        with patch.dict("sys.modules", {"gradio": mock_gr}):
            app = create_gradio_app(tmp_path, "audio/asr")

        assert app is not None
        mock_gr.Audio.assert_called()

    def test_create_audio_classification_app(self, tmp_path: Path) -> None:
        mock_gr = MagicMock()
        mock_gr.Interface.return_value = MagicMock()

        with patch.dict("sys.modules", {"gradio": mock_gr}):
            app = create_gradio_app(tmp_path, "audio/classification")

        assert app is not None

    def test_create_tabular_app(self, tmp_path: Path) -> None:
        mock_gr = MagicMock()
        mock_gr.Interface.return_value = MagicMock()

        with patch.dict("sys.modules", {"gradio": mock_gr}):
            app = create_gradio_app(tmp_path, "tabular/classification")

        assert app is not None
        mock_gr.File.assert_called()

    def test_create_multimodal_app(self, tmp_path: Path) -> None:
        mock_gr = MagicMock()
        mock_gr.Interface.return_value = MagicMock()

        with patch.dict("sys.modules", {"gradio": mock_gr}):
            app = create_gradio_app(tmp_path, "multimodal/vlm")

        assert app is not None

    def test_create_fallback_app(self, tmp_path: Path) -> None:
        mock_gr = MagicMock()
        mock_gr.Interface.return_value = MagicMock()

        with patch.dict("sys.modules", {"gradio": mock_gr}):
            app = create_gradio_app(tmp_path, "unknown/task")

        assert app is not None
        mock_gr.Interface.assert_called_once()

    def test_missing_gradio_raises(self, tmp_path: Path) -> None:
        with patch.dict("sys.modules", {"gradio": None}):
            with pytest.raises((ServingError, ImportError)):
                create_gradio_app(tmp_path, "text/chat")

    def test_custom_title(self, tmp_path: Path) -> None:
        mock_gr = MagicMock()
        mock_gr.ChatInterface.return_value = MagicMock()

        with patch.dict("sys.modules", {"gradio": mock_gr}):
            create_gradio_app(tmp_path, "text/chat", title="My Custom Title")

        call_kwargs = mock_gr.ChatInterface.call_args
        assert call_kwargs is not None
        assert "My Custom Title" in str(call_kwargs)


# ---------------------------------------------------------------------------
# Launch function tests
# ---------------------------------------------------------------------------


class TestLaunchGradioDemo:
    """Test launch_gradio_demo function."""

    def test_launch_auto_detect_failure(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()

        with pytest.raises(ServingError, match="Cannot auto-detect"):
            launch_gradio_demo(model_dir, task_type="auto")

    def test_launch_auto_detect_success(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "model_meta.json").write_text(json.dumps({"task": "text/chat"}))

        mock_gr = MagicMock()
        mock_app = MagicMock()
        mock_gr.ChatInterface.return_value = mock_app

        with patch.dict("sys.modules", {"gradio": mock_gr}):
            launch_gradio_demo(model_dir, task_type="auto", port=7860)

        mock_app.launch.assert_called_once_with(server_port=7860, share=False)

    def test_launch_explicit_task(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()

        mock_gr = MagicMock()
        mock_app = MagicMock()
        mock_gr.Interface.return_value = mock_app

        with patch.dict("sys.modules", {"gradio": mock_gr}):
            launch_gradio_demo(model_dir, task_type="vision/classification", port=8080, share=True)

        mock_app.launch.assert_called_once_with(server_port=8080, share=True)


# ---------------------------------------------------------------------------
# CLI tests
# ---------------------------------------------------------------------------


class TestGradioCLI:
    """Test the forge serve gradio CLI command."""

    def test_serve_gradio_command_exists(self) -> None:
        from forgeml.cli.serve import serve_app

        command_names = [cmd.name for cmd in serve_app.registered_commands]
        assert "gradio" in command_names

    def test_serve_gradio_nonexistent_model(self) -> None:
        from typer.testing import CliRunner

        from forgeml.cli.serve import serve_app

        runner = CliRunner()
        result = runner.invoke(serve_app, ["gradio", "--model", "/nonexistent/path"])
        assert result.exit_code != 0

    def test_serve_gradio_not_a_directory(self, tmp_path: Path) -> None:
        f = tmp_path / "file.txt"
        f.write_text("hi")

        from typer.testing import CliRunner

        from forgeml.cli.serve import serve_app

        runner = CliRunner()
        result = runner.invoke(serve_app, ["gradio", "--model", str(f)])
        assert result.exit_code != 0

    def test_serve_gradio_auto_detect_failure(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()

        from typer.testing import CliRunner

        from forgeml.cli.serve import serve_app

        runner = CliRunner()
        result = runner.invoke(serve_app, ["gradio", "--model", str(model_dir)])
        assert result.exit_code != 0
