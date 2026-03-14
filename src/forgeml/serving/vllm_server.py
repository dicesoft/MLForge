"""vLLM serving backend — high-throughput LLM inference with OpenAI-compatible API.

Manages a vLLM subprocess with health checks and clean shutdown.
Provides PagedAttention, continuous batching, and tensor parallelism.

Linux only — raises an actionable error on Windows/macOS with llama.cpp alternative.

Heavy dependencies (vllm) are NOT imported at module level.
"""

from __future__ import annotations

import atexit
import logging
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from forgeml.exceptions import ServingError
from forgeml.serving.base import BaseServingBackend

logger = logging.getLogger(__name__)


def _check_platform() -> None:
    """Raise ServingError if not running on Linux.

    vLLM requires Linux with CUDA support. On other platforms, users should
    use llama.cpp or Ollama for inference.

    Raises:
        ServingError: With actionable suggestion for alternative serving.
    """
    if sys.platform != "linux":
        platform_name = "macOS" if sys.platform == "darwin" else "Windows"
        raise ServingError(
            f"vLLM serving is only supported on Linux (current: {platform_name}).\n"
            "On this platform, consider these alternatives:\n"
            "  - llama.cpp: forge serve llamacpp --model model.gguf\n"
            "  - Ollama:    forge serve ollama --model model.gguf --name my-model"
        )


def _check_vllm_available() -> None:
    """Check that vllm is importable.

    Raises:
        ServingError: If vllm is not installed.
    """
    import importlib.util

    if importlib.util.find_spec("vllm") is None:
        raise ServingError("vLLM is not installed. Install with: pip install 'forgeml[vllm]'")


def _is_port_in_use(port: int) -> bool:
    """Check if a TCP port is already in use."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
            return False
        except OSError:
            return True


class VLLMServer(BaseServingBackend):
    """vLLM serving backend for high-throughput LLM inference.

    Starts vLLM as a subprocess with the OpenAI-compatible API server.
    Supports tensor-parallel, gpu-memory-utilization, and max-model-len options.

    Attributes:
        model_path: Path to the HuggingFace model directory.
        port: Port number the server listens on.
    """

    def __init__(self) -> None:
        super().__init__()
        self.model_path: Path | None = None
        self._registered_atexit: bool = False

    @property
    def name(self) -> str:
        return "vllm"

    def start(
        self,
        model_path: str | Path,
        *,
        port: int = 8000,
        tensor_parallel: int = 1,
        gpu_memory_utilization: float = 0.9,
        max_model_len: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Start the vLLM OpenAI-compatible API server.

        Args:
            model_path: Path to the HuggingFace model directory or model name.
            port: Port to listen on (default: 8000).
            tensor_parallel: Number of tensor parallel GPUs (default: 1).
            gpu_memory_utilization: Fraction of GPU memory to use (default: 0.9).
            max_model_len: Maximum model context length (auto-detected if None).
            **kwargs: Additional vLLM server arguments.

        Raises:
            ServingError: If platform check fails, vLLM is not installed,
                port is in use, or the server fails to start.
        """
        _check_platform()
        _check_vllm_available()

        model = Path(model_path)
        if model.is_dir() and not model.exists():
            raise ServingError(f"Model path does not exist: {model}")

        if self._process is not None:
            raise ServingError("vLLM server is already running. Stop it first.")

        if _is_port_in_use(port):
            raise ServingError(
                f"Port {port} is already in use. "
                f"Choose a different port with --port or stop the process using it."
            )

        self.model_path = model
        self._port = port

        cmd = [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            str(model_path),
            "--port",
            str(port),
            "--tensor-parallel-size",
            str(tensor_parallel),
            "--gpu-memory-utilization",
            str(gpu_memory_utilization),
        ]
        if max_model_len is not None:
            cmd.extend(["--max-model-len", str(max_model_len)])

        try:
            self._process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        except FileNotFoundError as exc:
            raise ServingError(
                f"Failed to start vLLM server: {exc}. "
                "Ensure Python and vLLM are properly installed."
            ) from exc
        except OSError as exc:
            raise ServingError(f"Failed to start vLLM server: {exc}") from exc

        # Register cleanup handler on first start
        if not self._registered_atexit:
            atexit.register(self._cleanup)
            self._registered_atexit = True

        logger.info("vLLM server starting on port %d with model %s", port, model_path)

    def stop(self, timeout: float = 10.0) -> None:
        """Gracefully stop the vLLM server subprocess.

        Sends SIGTERM first, then SIGKILL after timeout.

        Args:
            timeout: Seconds to wait for graceful shutdown before force-killing.
        """
        if self._process is None:
            return

        try:
            self._process.terminate()
            self._process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait(timeout=2.0)
        finally:
            self._process = None

        logger.info("vLLM server stopped.")

    def health_check(self) -> bool:
        """Check if the vLLM server is responding on its health endpoint.

        Returns:
            True if the server responds with HTTP 200, False otherwise.
        """
        try:
            import httpx

            resp = httpx.get(
                f"http://127.0.0.1:{self._port}/health",
                timeout=5.0,
            )
            return resp.status_code == 200
        except Exception:
            return False

    def wait_until_ready(self, timeout: float = 120.0) -> None:
        """Poll the health endpoint until the vLLM server is ready.

        vLLM can take a while to load large models, so the default timeout
        is higher (120s) than the base class.

        Args:
            timeout: Maximum seconds to wait for the server to become ready.

        Raises:
            ServingError: If the server doesn't become ready within the timeout,
                or if the process exits unexpectedly.
        """
        start = time.monotonic()
        poll_interval = 2.0

        while time.monotonic() - start < timeout:
            # Check if process died
            if self._process is not None and self._process.poll() is not None:
                stderr = ""
                if self._process.stderr:
                    stderr = self._process.stderr.read()
                self._process = None
                raise ServingError(
                    "vLLM server exited unexpectedly."
                    + (f"\n{stderr.strip()}" if stderr.strip() else "")
                )

            if self.health_check():
                return

            time.sleep(poll_interval)

        raise ServingError(
            f"vLLM server did not become ready within {timeout}s. Check the model and server logs."
        )

    @property
    def is_running(self) -> bool:
        """Check if the vLLM server process is still running."""
        if self._process is None:
            return False
        return self._process.poll() is None

    def _cleanup(self) -> None:
        """Atexit handler -- ensure the server is stopped on Python exit."""
        self.stop()
