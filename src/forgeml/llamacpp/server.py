"""llama.cpp server wrapper — subprocess lifecycle management."""

from __future__ import annotations

import atexit
import socket
import subprocess
import time
from pathlib import Path

import httpx

from forgeml.exceptions import LlamaCppError


class LlamaCppServer:
    """Manages a llama-server subprocess with health checks and clean shutdown.

    Attributes:
        model_path: Path to the GGUF model file.
        port: Port number the server listens on.
        process: The subprocess handle, or None if not running.
    """

    def __init__(self) -> None:
        self.model_path: Path | None = None
        self.port: int = 8080
        self.process: subprocess.Popen[str] | None = None
        self._registered_atexit: bool = False

    def start(
        self,
        model_path: str | Path,
        *,
        port: int = 8080,
        ctx_size: int = 2048,
        gpu_layers: int = -1,
        binary: str | None = None,
    ) -> None:
        """Start the llama-server subprocess.

        Args:
            model_path: Path to the GGUF model file.
            port: Port to listen on.
            ctx_size: Context window size.
            gpu_layers: Number of layers to offload to GPU (-1 for all).
            binary: Path to the llama-server binary. If None, uses "llama-server" from PATH.

        Raises:
            LlamaCppError: If the model file doesn't exist, port is in use,
                or the server fails to start.
        """
        model = Path(model_path)
        if not model.exists():
            raise LlamaCppError(f"Model file not found: {model}")

        if self.process is not None:
            raise LlamaCppError("Server is already running. Stop it first.")

        if _is_port_in_use(port):
            raise LlamaCppError(
                f"Port {port} is already in use. "
                f"Choose a different port with --port or stop the process using it."
            )

        self.model_path = model
        self.port = port

        cmd = [
            binary or "llama-server",
            "--model",
            str(model),
            "--port",
            str(port),
            "--ctx-size",
            str(ctx_size),
            "--n-gpu-layers",
            str(gpu_layers),
        ]

        try:
            self.process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                shell=False,  # noqa: S603
            )
        except FileNotFoundError as exc:
            raise LlamaCppError(
                "llama-server binary not found. "
                "Install llama.cpp or ensure llama-server is on your PATH."
            ) from exc
        except OSError as exc:
            raise LlamaCppError(f"Failed to start llama-server: {exc}") from exc

        # Register cleanup handler on first start
        if not self._registered_atexit:
            atexit.register(self._cleanup)
            self._registered_atexit = True

    def stop(self, timeout: float = 5.0) -> None:
        """Gracefully stop the server subprocess.

        Sends SIGTERM first, then SIGKILL after timeout.

        Args:
            timeout: Seconds to wait for graceful shutdown before force-killing.
        """
        if self.process is None:
            return

        try:
            self.process.terminate()
            self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=2.0)
        finally:
            self.process = None

    def health_check(self) -> bool:
        """Check if the server is responding on its health endpoint.

        Returns:
            True if the server responds with HTTP 200, False otherwise.
        """
        try:
            resp = httpx.get(
                f"http://127.0.0.1:{self.port}/health",
                timeout=2.0,
            )
            return resp.status_code == 200
        except (httpx.ConnectError, httpx.TimeoutException, OSError):
            return False

    def wait_until_ready(self, timeout: float = 30.0) -> None:
        """Poll the health endpoint until the server is ready.

        Args:
            timeout: Maximum seconds to wait for the server to become ready.

        Raises:
            LlamaCppError: If the server doesn't become ready within the timeout,
                or if the process exits unexpectedly.
        """
        start = time.monotonic()
        poll_interval = 0.5

        while time.monotonic() - start < timeout:
            # Check if process died
            if self.process is not None and self.process.poll() is not None:
                stderr = ""
                if self.process.stderr:
                    stderr = self.process.stderr.read()
                self.process = None
                raise LlamaCppError(
                    "llama-server exited unexpectedly."
                    + (f"\n{stderr.strip()}" if stderr.strip() else "")
                )

            if self.health_check():
                return

            time.sleep(poll_interval)

        raise LlamaCppError(
            f"llama-server did not become ready within {timeout}s. "
            f"Check the model file and server logs."
        )

    @property
    def is_running(self) -> bool:
        """Check if the server process is still running."""
        if self.process is None:
            return False
        return self.process.poll() is None

    @property
    def base_url(self) -> str:
        """Return the server's base URL."""
        return f"http://127.0.0.1:{self.port}"

    def _cleanup(self) -> None:
        """Atexit handler — ensure the server is stopped on Python exit."""
        self.stop()


def _is_port_in_use(port: int) -> bool:
    """Check if a TCP port is already in use.

    Args:
        port: Port number to check.

    Returns:
        True if the port is in use, False otherwise.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
            return False
        except OSError:
            return True
