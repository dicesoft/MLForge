"""Base serving backend ABC for model inference servers."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from forgeml.exceptions import ServingError


class BaseServingBackend(ABC):
    """Abstract base class for serving backends.

    Provides a common interface for starting, stopping, and health-checking
    model serving processes. Follows the same subprocess lifecycle pattern
    as LlamaCppServer.

    Subclasses must implement:
        - name: The serving backend name.
        - start(): Start the serving process.
        - stop(): Stop the serving process.
        - health_check(): Check if the server is healthy.
        - is_running: Whether the server process is alive.
    """

    def __init__(self) -> None:
        self._port: int = 8080
        self._process: Any = None

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the serving backend name (e.g. 'vllm', 'gradio')."""

    @abstractmethod
    def start(self, model_path: str | Path, *, port: int = 8080, **kwargs: Any) -> None:
        """Start the serving process.

        Args:
            model_path: Path to the model directory or file.
            port: Port to listen on.
            **kwargs: Backend-specific options.

        Raises:
            ServingError: If the server fails to start.
        """

    @abstractmethod
    def stop(self, timeout: float = 10.0) -> None:
        """Stop the serving process.

        Args:
            timeout: Seconds to wait for graceful shutdown before force-killing.
        """

    @abstractmethod
    def health_check(self) -> bool:
        """Check if the server is responding.

        Returns:
            True if the server is healthy, False otherwise.
        """

    @property
    @abstractmethod
    def is_running(self) -> bool:
        """Return whether the server process is still running."""

    @property
    def base_url(self) -> str:
        """Return the server's base URL."""
        return f"http://127.0.0.1:{self._port}"

    def get_url(self) -> str:
        """Return the server's base URL (alias for base_url property)."""
        return self.base_url

    def wait_until_ready(self, timeout: float = 60.0) -> None:
        """Poll the health endpoint until the server is ready.

        Args:
            timeout: Maximum seconds to wait.

        Raises:
            ServingError: If the server doesn't become ready within timeout.
        """
        start = time.monotonic()
        poll_interval = 1.0

        while time.monotonic() - start < timeout:
            if self.health_check():
                return
            time.sleep(poll_interval)

        raise ServingError(
            f"{self.name} server did not become ready within {timeout}s. "
            f"Check the model and server logs."
        )
