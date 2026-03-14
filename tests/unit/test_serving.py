"""Unit tests for Stage 6: Serving + Chat.

Tests cover:
- LlamaCppServer lifecycle (start, stop, health check)
- Port conflict detection
- Ollama Modelfile generation and command construction
- ChatSession REPL input parsing and special commands
- Clean shutdown behavior
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import MagicMock, mock_open, patch

import pytest


# ---------------------------------------------------------------------------
# LlamaCppServer tests
# ---------------------------------------------------------------------------


class TestLlamaCppServer:
    """Tests for the llama.cpp server wrapper."""

    def test_start_missing_model(self, tmp_path: Path) -> None:
        """Starting with a non-existent model raises LlamaCppError."""
        from forgeml.llamacpp.server import LlamaCppServer
        from forgeml.exceptions import LlamaCppError

        server = LlamaCppServer()
        with pytest.raises(LlamaCppError, match="Model file not found"):
            server.start(tmp_path / "nonexistent.gguf")

    def test_start_already_running(self, tmp_path: Path) -> None:
        """Starting when already running raises LlamaCppError."""
        from forgeml.llamacpp.server import LlamaCppServer
        from forgeml.exceptions import LlamaCppError

        model_file = tmp_path / "model.gguf"
        model_file.write_text("fake")

        server = LlamaCppServer()
        server.process = MagicMock()  # Simulate running process

        with pytest.raises(LlamaCppError, match="already running"):
            server.start(model_file)

    @patch("forgeml.llamacpp.server._is_port_in_use", return_value=True)
    def test_start_port_conflict(self, mock_port: MagicMock, tmp_path: Path) -> None:
        """Starting with a port already in use raises LlamaCppError."""
        from forgeml.llamacpp.server import LlamaCppServer
        from forgeml.exceptions import LlamaCppError

        model_file = tmp_path / "model.gguf"
        model_file.write_text("fake")

        server = LlamaCppServer()
        with pytest.raises(LlamaCppError, match="Port .* already in use"):
            server.start(model_file, port=8080)

    @patch("forgeml.llamacpp.server._is_port_in_use", return_value=False)
    @patch("subprocess.Popen")
    def test_start_success(
        self, mock_popen: MagicMock, mock_port: MagicMock, tmp_path: Path
    ) -> None:
        """Successful server start creates a subprocess."""
        from forgeml.llamacpp.server import LlamaCppServer

        model_file = tmp_path / "model.gguf"
        model_file.write_text("fake")

        mock_proc = MagicMock()
        mock_popen.return_value = mock_proc

        server = LlamaCppServer()
        server.start(model_file, port=9090, ctx_size=4096, gpu_layers=32)

        assert server.process is mock_proc
        assert server.port == 9090
        mock_popen.assert_called_once()

        # Verify command arguments
        cmd = mock_popen.call_args[0][0]
        assert cmd[0] == "llama-server"
        assert "--model" in cmd
        assert str(model_file) in cmd
        assert "--port" in cmd
        assert "9090" in cmd
        assert "--ctx-size" in cmd
        assert "4096" in cmd
        assert "--n-gpu-layers" in cmd
        assert "32" in cmd

    @patch("forgeml.llamacpp.server._is_port_in_use", return_value=False)
    def test_start_binary_not_found(self, mock_port: MagicMock, tmp_path: Path) -> None:
        """Starting when llama-server is not on PATH raises LlamaCppError."""
        from forgeml.llamacpp.server import LlamaCppServer
        from forgeml.exceptions import LlamaCppError

        model_file = tmp_path / "model.gguf"
        model_file.write_text("fake")

        server = LlamaCppServer()
        with patch("subprocess.Popen", side_effect=FileNotFoundError("not found")):
            with pytest.raises(LlamaCppError, match="llama-server binary not found"):
                server.start(model_file)

    def test_stop_not_running(self) -> None:
        """Stopping when not running is a no-op."""
        from forgeml.llamacpp.server import LlamaCppServer

        server = LlamaCppServer()
        server.stop()  # Should not raise

    def test_stop_graceful(self) -> None:
        """Stop sends terminate and waits."""
        from forgeml.llamacpp.server import LlamaCppServer

        server = LlamaCppServer()
        mock_proc = MagicMock()
        server.process = mock_proc

        server.stop()

        mock_proc.terminate.assert_called_once()
        mock_proc.wait.assert_called_once()
        assert server.process is None

    def test_stop_force_kill(self) -> None:
        """Stop force-kills after timeout."""
        from forgeml.llamacpp.server import LlamaCppServer

        server = LlamaCppServer()
        mock_proc = MagicMock()
        mock_proc.wait.side_effect = [subprocess.TimeoutExpired(cmd="x", timeout=5), None]
        server.process = mock_proc

        server.stop(timeout=1.0)

        mock_proc.terminate.assert_called_once()
        mock_proc.kill.assert_called_once()
        assert server.process is None

    @patch("httpx.get")
    def test_health_check_healthy(self, mock_get: MagicMock) -> None:
        """Health check returns True when server responds 200."""
        from forgeml.llamacpp.server import LlamaCppServer

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_get.return_value = mock_resp

        server = LlamaCppServer()
        server.port = 8080
        assert server.health_check() is True

    @patch("httpx.get")
    def test_health_check_unhealthy(self, mock_get: MagicMock) -> None:
        """Health check returns False on non-200 response."""
        from forgeml.llamacpp.server import LlamaCppServer

        mock_resp = MagicMock()
        mock_resp.status_code = 503
        mock_get.return_value = mock_resp

        server = LlamaCppServer()
        server.port = 8080
        assert server.health_check() is False

    def test_health_check_connection_error(self) -> None:
        """Health check returns False on connection error."""
        import httpx

        from forgeml.llamacpp.server import LlamaCppServer

        server = LlamaCppServer()
        server.port = 8080
        with patch("httpx.get", side_effect=httpx.ConnectError("connection refused")):
            assert server.health_check() is False

    def test_is_running_no_process(self) -> None:
        """is_running returns False when no process."""
        from forgeml.llamacpp.server import LlamaCppServer

        server = LlamaCppServer()
        assert server.is_running is False

    def test_is_running_active(self) -> None:
        """is_running returns True when process hasn't exited."""
        from forgeml.llamacpp.server import LlamaCppServer

        server = LlamaCppServer()
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        server.process = mock_proc
        assert server.is_running is True

    def test_is_running_exited(self) -> None:
        """is_running returns False when process has exited."""
        from forgeml.llamacpp.server import LlamaCppServer

        server = LlamaCppServer()
        mock_proc = MagicMock()
        mock_proc.poll.return_value = 1
        server.process = mock_proc
        assert server.is_running is False

    def test_base_url(self) -> None:
        """base_url returns the correct URL with port."""
        from forgeml.llamacpp.server import LlamaCppServer

        server = LlamaCppServer()
        server.port = 9090
        assert server.base_url == "http://127.0.0.1:9090"


class TestPortDetection:
    """Tests for port conflict detection."""

    def test_is_port_in_use_free(self) -> None:
        """_is_port_in_use returns False for a free port."""
        from forgeml.llamacpp.server import _is_port_in_use

        # Port 0 lets the OS pick a free port, but we test with a high port
        # that is very unlikely to be in use
        import socket

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        # Port is now free since we closed the socket
        assert _is_port_in_use(port) is False

    def test_is_port_in_use_occupied(self) -> None:
        """_is_port_in_use returns True when port is occupied."""
        from forgeml.llamacpp.server import _is_port_in_use

        import socket

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
            s.listen(1)
            # Port is in use while socket is open
            assert _is_port_in_use(port) is True


# ---------------------------------------------------------------------------
# Ollama integration tests
# ---------------------------------------------------------------------------


class TestOllamaIntegration:
    """Tests for Ollama Modelfile generation and commands."""

    def test_generate_modelfile_basic(self, tmp_path: Path) -> None:
        """Modelfile has FROM directive with resolved path."""
        from forgeml.llamacpp.ollama import generate_modelfile

        gguf = tmp_path / "model.gguf"
        gguf.write_text("fake")

        content = generate_modelfile(gguf)
        assert content.startswith("FROM ")
        assert str(gguf.resolve()) in content

    def test_generate_modelfile_with_template(self, tmp_path: Path) -> None:
        """Modelfile includes TEMPLATE directive when template is given."""
        from forgeml.llamacpp.ollama import generate_modelfile

        gguf = tmp_path / "model.gguf"
        gguf.write_text("fake")

        content = generate_modelfile(gguf, template="chatml")
        assert "TEMPLATE" in content
        assert "<|im_start|>" in content

    def test_generate_modelfile_with_parameters(self, tmp_path: Path) -> None:
        """Modelfile includes PARAMETER directives."""
        from forgeml.llamacpp.ollama import generate_modelfile

        gguf = tmp_path / "model.gguf"
        gguf.write_text("fake")

        content = generate_modelfile(gguf, parameters={"temperature": 0.7, "top_p": 0.9})
        assert "PARAMETER temperature 0.7" in content
        assert "PARAMETER top_p 0.9" in content

    def test_generate_modelfile_with_system_prompt(self, tmp_path: Path) -> None:
        """Modelfile includes SYSTEM directive."""
        from forgeml.llamacpp.ollama import generate_modelfile

        gguf = tmp_path / "model.gguf"
        gguf.write_text("fake")

        content = generate_modelfile(gguf, system_prompt="You are helpful.")
        assert "SYSTEM" in content
        assert "You are helpful." in content

    def test_generate_modelfile_full(self, tmp_path: Path) -> None:
        """Modelfile with all directives has correct structure."""
        from forgeml.llamacpp.ollama import generate_modelfile

        gguf = tmp_path / "model.gguf"
        gguf.write_text("fake")

        content = generate_modelfile(
            gguf,
            template="llama",
            parameters={"temperature": 0.8},
            system_prompt="Be concise.",
        )
        lines = content.strip().split("\n")
        # FROM should be first
        assert lines[0].startswith("FROM ")
        # Should contain all directives
        assert any("TEMPLATE" in l for l in lines)
        assert any("SYSTEM" in l for l in lines)
        assert any("PARAMETER" in l for l in lines)

    def test_detect_template_llama3(self) -> None:
        """Detects llama3 template for llama-3 models."""
        from forgeml.llamacpp.ollama import detect_template

        assert detect_template("llama-3-8b-instruct") == "llama3"
        assert detect_template("Llama3-70B") == "llama3"

    def test_detect_template_llama(self) -> None:
        """Detects llama template for llama 2 models."""
        from forgeml.llamacpp.ollama import detect_template

        assert detect_template("llama-2-7b") == "llama"

    def test_detect_template_mistral(self) -> None:
        """Detects mistral template for mistral/mixtral models."""
        from forgeml.llamacpp.ollama import detect_template

        assert detect_template("mistral-7b-instruct") == "mistral"
        assert detect_template("mixtral-8x7b") == "mistral"

    def test_detect_template_chatml(self) -> None:
        """Detects chatml template for qwen/yi models."""
        from forgeml.llamacpp.ollama import detect_template

        assert detect_template("qwen-7b") == "chatml"
        assert detect_template("yi-34b") == "chatml"

    def test_detect_template_unknown(self) -> None:
        """Returns None for unrecognized model names."""
        from forgeml.llamacpp.ollama import detect_template

        assert detect_template("some-custom-model") is None

    @patch("shutil.which", return_value=None)
    def test_check_ollama_not_installed(self, mock_which: MagicMock) -> None:
        """check_ollama_installed returns False when ollama not on PATH."""
        from forgeml.llamacpp.ollama import check_ollama_installed

        assert check_ollama_installed() is False

    @patch("shutil.which", return_value="/usr/bin/ollama")
    def test_check_ollama_installed(self, mock_which: MagicMock) -> None:
        """check_ollama_installed returns True when ollama is found."""
        from forgeml.llamacpp.ollama import check_ollama_installed

        assert check_ollama_installed() is True

    @patch("shutil.which", return_value=None)
    def test_create_ollama_model_not_installed(self, mock_which: MagicMock, tmp_path: Path) -> None:
        """create_ollama_model raises when Ollama is not installed."""
        from forgeml.llamacpp.ollama import create_ollama_model
        from forgeml.exceptions import LlamaCppError

        gguf = tmp_path / "model.gguf"
        gguf.write_text("fake")

        with pytest.raises(LlamaCppError, match="Ollama is not installed"):
            create_ollama_model("test-model", gguf)

    @patch("shutil.which", return_value="/usr/bin/ollama")
    def test_create_ollama_model_missing_gguf(self, mock_which: MagicMock, tmp_path: Path) -> None:
        """create_ollama_model raises when GGUF file doesn't exist."""
        from forgeml.llamacpp.ollama import create_ollama_model
        from forgeml.exceptions import LlamaCppError

        with pytest.raises(LlamaCppError, match="GGUF file not found"):
            create_ollama_model("test-model", tmp_path / "nonexistent.gguf")

    @patch("forgeml.llamacpp.ollama.safe_run")
    @patch("shutil.which", return_value="/usr/bin/ollama")
    def test_create_ollama_model_success(
        self,
        mock_which: MagicMock,
        mock_safe_run: MagicMock,
        tmp_path: Path,
    ) -> None:
        """create_ollama_model calls ollama create with correct arguments."""
        from forgeml.llamacpp.ollama import create_ollama_model

        gguf = tmp_path / "model.gguf"
        gguf.write_text("fake")

        mock_result = MagicMock()
        mock_result.stdout = "success"
        mock_safe_run.return_value = mock_result

        output = create_ollama_model("my-model", gguf, template="chatml")

        mock_safe_run.assert_called_once()
        cmd = mock_safe_run.call_args[0][0]
        assert cmd[0] == "ollama"
        assert cmd[1] == "create"
        assert cmd[2] == "my-model"
        assert "-f" in cmd
        assert output == "success"

        # Verify Modelfile was cleaned up
        modelfile_path = tmp_path / "Modelfile.my-model"
        assert not modelfile_path.exists()


# ---------------------------------------------------------------------------
# ChatSession tests
# ---------------------------------------------------------------------------


class TestChatSession:
    """Tests for the ChatSession REPL logic."""

    def test_init_no_system_prompt(self) -> None:
        """Session starts with empty history when no system prompt."""
        from forgeml.llamacpp.chat import ChatSession

        session = ChatSession("http://localhost:8080")
        assert session.history == []

    def test_init_with_system_prompt(self) -> None:
        """Session starts with system message in history."""
        from forgeml.llamacpp.chat import ChatSession

        session = ChatSession("http://localhost:8080", system_prompt="Be helpful.")
        assert len(session.history) == 1
        assert session.history[0]["role"] == "system"
        assert session.history[0]["content"] == "Be helpful."

    def test_clear_history_no_system(self) -> None:
        """clear_history empties history when no system prompt."""
        from forgeml.llamacpp.chat import ChatSession

        session = ChatSession("http://localhost:8080")
        session.history.append({"role": "user", "content": "hi"})
        session.clear_history()
        assert session.history == []

    def test_clear_history_with_system(self) -> None:
        """clear_history keeps system prompt."""
        from forgeml.llamacpp.chat import ChatSession

        session = ChatSession("http://localhost:8080", system_prompt="Test")
        session.history.append({"role": "user", "content": "hi"})
        session.clear_history()
        assert len(session.history) == 1
        assert session.history[0]["role"] == "system"

    def test_set_system_prompt(self) -> None:
        """set_system_prompt updates and clears history."""
        from forgeml.llamacpp.chat import ChatSession

        session = ChatSession("http://localhost:8080")
        session.history.append({"role": "user", "content": "hi"})
        session.set_system_prompt("New prompt")
        assert session.system_prompt == "New prompt"
        assert len(session.history) == 1
        assert session.history[0]["content"] == "New prompt"

    def test_handle_command_exit(self) -> None:
        """Handle /exit returns None to signal quit."""
        from forgeml.llamacpp.chat import ChatSession

        session = ChatSession("http://localhost:8080")
        assert session.handle_command("/exit") is None

    def test_handle_command_quit(self) -> None:
        """Handle /quit returns None to signal quit."""
        from forgeml.llamacpp.chat import ChatSession

        session = ChatSession("http://localhost:8080")
        assert session.handle_command("/quit") is None

    def test_handle_command_clear(self) -> None:
        """Handle /clear clears history and returns message."""
        from forgeml.llamacpp.chat import ChatSession

        session = ChatSession("http://localhost:8080")
        session.history.append({"role": "user", "content": "hi"})
        result = session.handle_command("/clear")
        assert result == "Conversation cleared."
        assert session.history == []

    def test_handle_command_system_show(self) -> None:
        """Handle /system with no arg shows current prompt."""
        from forgeml.llamacpp.chat import ChatSession

        session = ChatSession("http://localhost:8080", system_prompt="Hello")
        result = session.handle_command("/system")
        assert "Hello" in result

    def test_handle_command_system_set(self) -> None:
        """Handle /system <prompt> sets new system prompt."""
        from forgeml.llamacpp.chat import ChatSession

        session = ChatSession("http://localhost:8080")
        result = session.handle_command("/system Be concise")
        assert "updated" in result.lower()
        assert session.system_prompt == "Be concise"

    def test_handle_command_unknown(self) -> None:
        """Handle unknown command returns error message."""
        from forgeml.llamacpp.chat import ChatSession

        session = ChatSession("http://localhost:8080")
        result = session.handle_command("/unknown")
        assert "Unknown command" in result

    def test_base_url_trailing_slash(self) -> None:
        """URL trailing slashes are stripped."""
        from forgeml.llamacpp.chat import ChatSession

        session = ChatSession("http://localhost:8080/")
        assert session.base_url == "http://localhost:8080"


# ---------------------------------------------------------------------------
# Server wait_until_ready tests
# ---------------------------------------------------------------------------


class TestWaitUntilReady:
    """Tests for the wait_until_ready polling logic."""

    @patch("time.sleep")
    def test_wait_ready_immediate(self, mock_sleep: MagicMock) -> None:
        """Returns immediately if health check passes right away."""
        from forgeml.llamacpp.server import LlamaCppServer

        server = LlamaCppServer()
        server.process = MagicMock()
        server.process.poll.return_value = None

        with patch.object(server, "health_check", return_value=True):
            server.wait_until_ready(timeout=5.0)

    @patch("time.sleep")
    @patch("time.monotonic")
    def test_wait_ready_timeout(self, mock_time: MagicMock, mock_sleep: MagicMock) -> None:
        """Raises LlamaCppError after timeout."""
        from forgeml.llamacpp.server import LlamaCppServer
        from forgeml.exceptions import LlamaCppError

        # Simulate time passing beyond the timeout
        mock_time.side_effect = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]

        server = LlamaCppServer()
        server.process = MagicMock()
        server.process.poll.return_value = None

        with patch.object(server, "health_check", return_value=False):
            with pytest.raises(LlamaCppError, match="did not become ready"):
                server.wait_until_ready(timeout=3.0)

    @patch("time.sleep")
    def test_wait_ready_process_exits(self, mock_sleep: MagicMock) -> None:
        """Raises LlamaCppError if the process exits during wait."""
        from forgeml.llamacpp.server import LlamaCppServer
        from forgeml.exceptions import LlamaCppError

        server = LlamaCppServer()
        mock_proc = MagicMock()
        mock_proc.poll.return_value = 1  # Process exited
        mock_proc.stderr = MagicMock()
        mock_proc.stderr.read.return_value = "some error"
        server.process = mock_proc

        with patch.object(server, "health_check", return_value=False):
            with pytest.raises(LlamaCppError, match="exited unexpectedly"):
                server.wait_until_ready(timeout=5.0)


# ---------------------------------------------------------------------------
# ChatSession model field tests
# ---------------------------------------------------------------------------


class TestChatSessionModel:
    """Tests for the ChatSession model parameter (Ollama fix)."""

    def test_init_with_model(self) -> None:
        """ChatSession stores the model name."""
        from forgeml.llamacpp.chat import ChatSession

        session = ChatSession("http://localhost:11434", model="llama3")
        assert session.model == "llama3"

    def test_init_without_model(self) -> None:
        """ChatSession defaults model to None."""
        from forgeml.llamacpp.chat import ChatSession

        session = ChatSession("http://localhost:11434")
        assert session.model is None

    @patch("httpx.stream")
    def test_send_message_includes_model_in_payload(self, mock_stream: MagicMock) -> None:
        """Payload includes 'model' when model is set."""
        import json as _json
        from forgeml.llamacpp.chat import ChatSession

        # Mock the streaming response
        mock_resp = MagicMock()
        mock_resp.__enter__ = MagicMock(return_value=mock_resp)
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_resp.status_code = 200
        mock_resp.iter_lines.return_value = [
            'data: {"choices":[{"delta":{"content":"hi"}}]}',
            "data: [DONE]",
        ]
        mock_stream.return_value = mock_resp

        session = ChatSession("http://localhost:11434", model="llama3")
        session.send_message("hello")

        # Verify the payload
        call_kwargs = mock_stream.call_args
        payload = call_kwargs.kwargs.get("json") or call_kwargs[1].get("json")
        assert payload["model"] == "llama3"

    @patch("httpx.stream")
    def test_send_message_no_model_when_not_set(self, mock_stream: MagicMock) -> None:
        """Payload omits 'model' when model is not set."""
        from forgeml.llamacpp.chat import ChatSession

        mock_resp = MagicMock()
        mock_resp.__enter__ = MagicMock(return_value=mock_resp)
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_resp.status_code = 200
        mock_resp.iter_lines.return_value = [
            'data: {"choices":[{"delta":{"content":"hi"}}]}',
            "data: [DONE]",
        ]
        mock_stream.return_value = mock_resp

        session = ChatSession("http://localhost:8080")
        session.send_message("hello")

        call_kwargs = mock_stream.call_args
        payload = call_kwargs.kwargs.get("json") or call_kwargs[1].get("json")
        assert "model" not in payload


# ---------------------------------------------------------------------------
# Ollama validation tests
# ---------------------------------------------------------------------------


class TestOllamaValidation:
    """Tests for model path validation in create_ollama_model."""

    @patch("shutil.which", return_value="/usr/bin/ollama")
    def test_create_ollama_model_directory_not_gguf(
        self, mock_which: MagicMock, tmp_path: Path
    ) -> None:
        """create_ollama_model rejects plain directories."""
        from forgeml.llamacpp.ollama import create_ollama_model
        from forgeml.exceptions import LlamaCppError

        plain_dir = tmp_path / "some_dir"
        plain_dir.mkdir()

        with pytest.raises(LlamaCppError, match="is a directory"):
            create_ollama_model("test", plain_dir)

    @patch("shutil.which", return_value="/usr/bin/ollama")
    def test_create_ollama_model_lora_adapter_dir(
        self, mock_which: MagicMock, tmp_path: Path
    ) -> None:
        """create_ollama_model rejects LoRA adapter directories with guidance."""
        from forgeml.llamacpp.ollama import create_ollama_model
        from forgeml.exceptions import LlamaCppError

        lora_dir = tmp_path / "lora_adapter"
        lora_dir.mkdir()
        (lora_dir / "adapter_config.json").write_text("{}")

        with pytest.raises(LlamaCppError, match="LoRA adapter directory"):
            create_ollama_model("test", lora_dir)

    @patch("shutil.which", return_value="/usr/bin/ollama")
    def test_create_ollama_model_hf_model_dir(self, mock_which: MagicMock, tmp_path: Path) -> None:
        """create_ollama_model rejects HuggingFace model directories."""
        from forgeml.llamacpp.ollama import create_ollama_model
        from forgeml.exceptions import LlamaCppError

        hf_dir = tmp_path / "hf_model"
        hf_dir.mkdir()
        (hf_dir / "config.json").write_text("{}")
        (hf_dir / "model.safetensors").write_text("fake")

        with pytest.raises(LlamaCppError, match="HuggingFace model directory"):
            create_ollama_model("test", hf_dir)

    @patch("shutil.which", return_value="/usr/bin/ollama")
    def test_create_ollama_model_wrong_extension(
        self, mock_which: MagicMock, tmp_path: Path
    ) -> None:
        """create_ollama_model rejects non-.gguf files."""
        from forgeml.llamacpp.ollama import create_ollama_model
        from forgeml.exceptions import LlamaCppError

        bad_file = tmp_path / "model.bin"
        bad_file.write_text("fake")

        with pytest.raises(LlamaCppError, match="not a GGUF file"):
            create_ollama_model("test", bad_file)


# ---------------------------------------------------------------------------
# Helper function tests
# ---------------------------------------------------------------------------


class TestHelperFunctions:
    """Tests for _is_hf_model_dir and _is_lora_adapter_dir."""

    def test_is_hf_model_dir_valid(self, tmp_path: Path) -> None:
        """Recognizes a valid HF model directory."""
        from forgeml.llamacpp.ollama import _is_hf_model_dir

        (tmp_path / "config.json").write_text("{}")
        (tmp_path / "model.safetensors").write_text("fake")
        assert _is_hf_model_dir(tmp_path) is True

    def test_is_hf_model_dir_with_bin(self, tmp_path: Path) -> None:
        """Recognizes a HF model directory with .bin weights."""
        from forgeml.llamacpp.ollama import _is_hf_model_dir

        (tmp_path / "config.json").write_text("{}")
        (tmp_path / "pytorch_model.bin").write_text("fake")
        assert _is_hf_model_dir(tmp_path) is True

    def test_is_hf_model_dir_no_config(self, tmp_path: Path) -> None:
        """Rejects directory without config.json."""
        from forgeml.llamacpp.ollama import _is_hf_model_dir

        (tmp_path / "model.safetensors").write_text("fake")
        assert _is_hf_model_dir(tmp_path) is False

    def test_is_hf_model_dir_no_weights(self, tmp_path: Path) -> None:
        """Rejects directory without weight files."""
        from forgeml.llamacpp.ollama import _is_hf_model_dir

        (tmp_path / "config.json").write_text("{}")
        assert _is_hf_model_dir(tmp_path) is False

    def test_is_hf_model_dir_not_dir(self, tmp_path: Path) -> None:
        """Rejects non-directory paths."""
        from forgeml.llamacpp.ollama import _is_hf_model_dir

        f = tmp_path / "file.txt"
        f.write_text("x")
        assert _is_hf_model_dir(f) is False

    def test_is_lora_adapter_dir_valid(self, tmp_path: Path) -> None:
        """Recognizes a valid LoRA adapter directory."""
        from forgeml.llamacpp.ollama import _is_lora_adapter_dir

        (tmp_path / "adapter_config.json").write_text("{}")
        assert _is_lora_adapter_dir(tmp_path) is True

    def test_is_lora_adapter_dir_no_config(self, tmp_path: Path) -> None:
        """Rejects directory without adapter_config.json."""
        from forgeml.llamacpp.ollama import _is_lora_adapter_dir

        assert _is_lora_adapter_dir(tmp_path) is False

    def test_is_lora_adapter_dir_not_dir(self, tmp_path: Path) -> None:
        """Rejects non-directory paths."""
        from forgeml.llamacpp.ollama import _is_lora_adapter_dir

        f = tmp_path / "file.txt"
        f.write_text("x")
        assert _is_lora_adapter_dir(f) is False


# ---------------------------------------------------------------------------
# Template detection with config.json tests
# ---------------------------------------------------------------------------


class TestDetectTemplateEnhanced:
    """Tests for enhanced detect_template with config.json reading."""

    def test_detect_template_from_config_json(self, tmp_path: Path) -> None:
        """Reads _name_or_path from config.json to detect template."""
        import json as _json
        from forgeml.llamacpp.ollama import detect_template

        config = {"_name_or_path": "meta-llama/Llama-3-8B-Instruct", "architectures": []}
        (tmp_path / "config.json").write_text(_json.dumps(config))

        assert detect_template(tmp_path) == "llama3"

    def test_detect_template_falls_back_to_architectures(self, tmp_path: Path) -> None:
        """Falls back to architectures field when _name_or_path doesn't match."""
        import json as _json
        from forgeml.llamacpp.ollama import detect_template

        config = {
            "_name_or_path": "/some/random/path/final",
            "architectures": ["MistralForCausalLM"],
        }
        (tmp_path / "config.json").write_text(_json.dumps(config))

        assert detect_template(tmp_path) == "mistral"

    def test_detect_template_string_still_works(self) -> None:
        """Backwards-compatible: string model names still work."""
        from forgeml.llamacpp.ollama import detect_template

        assert detect_template("llama-3-8b-instruct") == "llama3"
        assert detect_template("mistral-7b") == "mistral"
        assert detect_template("qwen-7b") == "chatml"
        assert detect_template("some-unknown-model") is None

    def test_detect_template_dir_without_config(self, tmp_path: Path) -> None:
        """Falls back to dir name when no config.json exists."""
        from forgeml.llamacpp.ollama import detect_template

        llama_dir = tmp_path / "llama-3-model"
        llama_dir.mkdir()

        assert detect_template(llama_dir) == "llama3"

    def test_detect_template_qwen_architecture(self, tmp_path: Path) -> None:
        """Detects chatml via Qwen2ForCausalLM architecture."""
        import json as _json
        from forgeml.llamacpp.ollama import detect_template

        config = {"_name_or_path": "output/final", "architectures": ["Qwen2ForCausalLM"]}
        (tmp_path / "config.json").write_text(_json.dumps(config))

        assert detect_template(tmp_path) == "chatml"
