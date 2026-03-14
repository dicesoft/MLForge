"""Unit tests for vLLM serving integration (Task 4B.3)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from forgeml.exceptions import ServingError
from forgeml.serving.base import BaseServingBackend
from forgeml.serving.vllm_server import VLLMServer, _check_platform

# ---------------------------------------------------------------------------
# BaseServingBackend ABC tests
# ---------------------------------------------------------------------------


class TestBaseServingBackend:
    """Test the BaseServingBackend ABC interface."""

    def test_cannot_instantiate_directly(self) -> None:
        with pytest.raises(TypeError):
            BaseServingBackend()  # type: ignore[abstract]

    def test_base_url_property(self) -> None:
        """Verify base_url returns correct format via a concrete subclass."""
        server = VLLMServer()
        server._port = 9999
        assert server.base_url == "http://127.0.0.1:9999"

    def test_get_url_alias(self) -> None:
        server = VLLMServer()
        server._port = 7777
        assert server.get_url() == "http://127.0.0.1:7777"


# ---------------------------------------------------------------------------
# Platform check tests
# ---------------------------------------------------------------------------


class TestVLLMPlatformCheck:
    """Test Linux-only platform requirement."""

    def test_check_platform_windows_raises(self) -> None:
        with patch("forgeml.serving.vllm_server.sys") as mock_sys:
            mock_sys.platform = "win32"
            with pytest.raises(ServingError, match="only supported on Linux"):
                _check_platform()

    def test_check_platform_macos_raises(self) -> None:
        with patch("forgeml.serving.vllm_server.sys") as mock_sys:
            mock_sys.platform = "darwin"
            with pytest.raises(ServingError, match="only supported on Linux"):
                _check_platform()

    def test_check_platform_linux_ok(self) -> None:
        with patch("forgeml.serving.vllm_server.sys") as mock_sys:
            mock_sys.platform = "linux"
            _check_platform()  # Should not raise

    def test_error_message_suggests_llamacpp(self) -> None:
        with patch("forgeml.serving.vllm_server.sys") as mock_sys:
            mock_sys.platform = "win32"
            with pytest.raises(ServingError, match="llama.cpp") as exc_info:
                _check_platform()
            msg = str(exc_info.value)
            assert "Ollama" in msg

    def test_error_message_shows_platform_name(self) -> None:
        with patch("forgeml.serving.vllm_server.sys") as mock_sys:
            mock_sys.platform = "darwin"
            with pytest.raises(ServingError, match="macOS"):
                _check_platform()


# ---------------------------------------------------------------------------
# VLLMServer basic tests
# ---------------------------------------------------------------------------


class TestVLLMServer:
    """Basic VLLMServer tests."""

    def test_name(self) -> None:
        server = VLLMServer()
        assert server.name == "vllm"

    def test_is_running_false_initially(self) -> None:
        server = VLLMServer()
        assert server.is_running is False

    def test_stop_noop_when_not_running(self) -> None:
        server = VLLMServer()
        server.stop()  # Should not raise

    def test_health_check_false_when_not_running(self) -> None:
        server = VLLMServer()
        assert server.health_check() is False


# ---------------------------------------------------------------------------
# Start tests (mocked)
# ---------------------------------------------------------------------------


class TestVLLMServerStart:
    """Test start() with mocked subprocess and platform."""

    def test_start_raises_on_wrong_platform(self) -> None:
        with patch("forgeml.serving.vllm_server.sys") as mock_sys:
            mock_sys.platform = "win32"
            server = VLLMServer()
            with pytest.raises(ServingError, match="only supported on Linux"):
                server.start("/some/model")

    def test_start_raises_if_vllm_not_installed(self) -> None:
        with (
            patch("forgeml.serving.vllm_server.sys") as mock_sys,
            patch("forgeml.serving.vllm_server._check_vllm_available") as mock_check,
        ):
            mock_sys.platform = "linux"
            mock_check.side_effect = ServingError("vLLM is not installed")
            server = VLLMServer()
            with pytest.raises(ServingError, match="not installed"):
                server.start("/some/model")

    def test_start_raises_if_already_running(self) -> None:
        with (
            patch("forgeml.serving.vllm_server.sys") as mock_sys,
            patch("forgeml.serving.vllm_server._check_vllm_available"),
        ):
            mock_sys.platform = "linux"
            server = VLLMServer()
            server._process = MagicMock()  # Fake running process
            with pytest.raises(ServingError, match="already running"):
                server.start("/some/model")

    def test_start_raises_if_port_in_use(self) -> None:
        with (
            patch("forgeml.serving.vllm_server.sys") as mock_sys,
            patch("forgeml.serving.vllm_server._check_vllm_available"),
            patch("forgeml.serving.vllm_server._is_port_in_use", return_value=True),
        ):
            mock_sys.platform = "linux"
            server = VLLMServer()
            with pytest.raises(ServingError, match="already in use"):
                server.start("/some/model", port=8000)

    def test_start_success(self) -> None:
        mock_process = MagicMock()
        mock_process.poll.return_value = None

        with (
            patch("forgeml.serving.vllm_server.sys") as mock_sys,
            patch("forgeml.serving.vllm_server._check_vllm_available"),
            patch("forgeml.serving.vllm_server._is_port_in_use", return_value=False),
            patch("forgeml.serving.vllm_server.subprocess.Popen", return_value=mock_process),
        ):
            mock_sys.platform = "linux"
            mock_sys.executable = "/usr/bin/python3"
            server = VLLMServer()
            server.start("/some/model", port=8000, tensor_parallel=2)

            assert server.is_running is True
            assert server._port == 8000

    def test_start_builds_correct_command(self) -> None:
        mock_process = MagicMock()
        mock_process.poll.return_value = None

        with (
            patch("forgeml.serving.vllm_server.sys") as mock_sys,
            patch("forgeml.serving.vllm_server._check_vllm_available"),
            patch("forgeml.serving.vllm_server._is_port_in_use", return_value=False),
            patch(
                "forgeml.serving.vllm_server.subprocess.Popen", return_value=mock_process
            ) as mock_popen,
        ):
            mock_sys.platform = "linux"
            mock_sys.executable = "/usr/bin/python3"
            server = VLLMServer()
            server.start(
                "/models/llama",
                port=9000,
                tensor_parallel=4,
                max_model_len=4096,
            )

            call_args = mock_popen.call_args
            cmd = call_args[0][0]
            assert "/usr/bin/python3" in cmd
            assert "-m" in cmd
            assert "vllm.entrypoints.openai.api_server" in cmd
            assert "--model" in cmd
            assert "/models/llama" in cmd
            assert "--port" in cmd
            assert "9000" in cmd
            assert "--tensor-parallel-size" in cmd
            assert "4" in cmd
            assert "--max-model-len" in cmd
            assert "4096" in cmd


# ---------------------------------------------------------------------------
# Stop tests
# ---------------------------------------------------------------------------


class TestVLLMServerStop:
    """Test stop() method."""

    def test_stop_terminates_process(self) -> None:
        mock_process = MagicMock()
        mock_process.wait.return_value = 0

        server = VLLMServer()
        server._process = mock_process
        server.stop()

        mock_process.terminate.assert_called_once()
        assert server._process is None

    def test_stop_force_kills_on_timeout(self) -> None:
        import subprocess as sp

        mock_process = MagicMock()
        mock_process.wait.side_effect = [sp.TimeoutExpired("cmd", 10), 0]

        server = VLLMServer()
        server._process = mock_process
        server.stop(timeout=1.0)

        mock_process.terminate.assert_called_once()
        mock_process.kill.assert_called_once()
        assert server._process is None


# ---------------------------------------------------------------------------
# Health check tests
# ---------------------------------------------------------------------------


class TestVLLMHealthCheck:
    """Test health_check() method."""

    def test_health_check_success(self) -> None:
        mock_response = MagicMock()
        mock_response.status_code = 200

        with patch("httpx.get", return_value=mock_response):
            server = VLLMServer()
            server._port = 8000
            assert server.health_check() is True

    def test_health_check_failure(self) -> None:
        import httpx

        with patch("httpx.get", side_effect=httpx.ConnectError("refused")):
            server = VLLMServer()
            assert server.health_check() is False

    def test_health_check_non_200(self) -> None:
        mock_response = MagicMock()
        mock_response.status_code = 503

        with patch("httpx.get", return_value=mock_response):
            server = VLLMServer()
            assert server.health_check() is False


# ---------------------------------------------------------------------------
# Wait until ready tests
# ---------------------------------------------------------------------------


class TestVLLMWaitUntilReady:
    """Test wait_until_ready() method."""

    def test_wait_succeeds_immediately(self) -> None:
        server = VLLMServer()
        server._process = MagicMock()
        server._process.poll.return_value = None

        with patch.object(server, "health_check", return_value=True):
            server.wait_until_ready(timeout=5.0)  # Should not raise

    def test_wait_raises_on_process_exit(self) -> None:
        mock_process = MagicMock()
        mock_process.poll.return_value = 1  # Exited with code 1
        mock_process.stderr = MagicMock()
        mock_process.stderr.read.return_value = "CUDA error"

        server = VLLMServer()
        server._process = mock_process

        with patch.object(server, "health_check", return_value=False):
            with pytest.raises(ServingError, match="exited unexpectedly"):
                server.wait_until_ready(timeout=5.0)

    def test_wait_raises_on_timeout(self) -> None:
        server = VLLMServer()
        server._process = MagicMock()
        server._process.poll.return_value = None

        with patch.object(server, "health_check", return_value=False):
            with pytest.raises(ServingError, match="did not become ready"):
                server.wait_until_ready(timeout=0.1)


# ---------------------------------------------------------------------------
# CLI tests
# ---------------------------------------------------------------------------


class TestVLLMCLI:
    """Test the forge serve vllm CLI command."""

    def test_serve_vllm_command_exists(self) -> None:
        from forgeml.cli.serve import serve_app

        command_names = [cmd.name for cmd in serve_app.registered_commands]
        assert "vllm" in command_names

    def test_serve_vllm_not_a_directory(self, tmp_path: Path) -> None:
        from typer.testing import CliRunner

        from forgeml.cli.serve import serve_app

        f = tmp_path / "model.bin"
        f.write_bytes(b"\x00")

        runner = CliRunner()
        result = runner.invoke(serve_app, ["vllm", "--model", str(f)])
        assert result.exit_code != 0
