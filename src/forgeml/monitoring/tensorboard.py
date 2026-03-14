"""TensorBoard wrapper for ForgeML training monitoring."""

from __future__ import annotations

import logging
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _wait_for_port(host: str, port: int, timeout: float = 10, interval: float = 0.3) -> bool:
    """Wait until a TCP port is accepting connections.

    Args:
        host: Hostname to connect to.
        port: Port number to check.
        timeout: Maximum seconds to wait.
        interval: Seconds between retry attempts.

    Returns:
        True if the port became available, False on timeout.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1):
                return True
        except OSError:
            time.sleep(interval)
    return False


def launch_tensorboard(
    log_dir: str,
    port: int = 6006,
    open_browser: bool = True,
) -> tuple[subprocess.Popen | None, str]:
    """Launch TensorBoard process and optionally open browser.

    Args:
        log_dir: Directory containing TensorBoard logs.
        port: Port to run TensorBoard on.
        open_browser: Whether to automatically open browser.

    Returns:
        Tuple of (subprocess.Popen or None, URL string).
    """
    log_dir = str(Path(log_dir).resolve())
    url = f"http://localhost:{port}"

    try:
        proc = subprocess.Popen(
            [sys.executable, "-m", "tensorboard.main", "--logdir", log_dir, "--port", str(port)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        if open_browser:
            if _wait_for_port("localhost", port):
                webbrowser.open(url)
            else:
                exit_code = proc.poll()
                if exit_code is not None:
                    logger.warning("TensorBoard crashed on startup (exit code %s)", exit_code)
                else:
                    logger.warning(
                        "TensorBoard did not start within timeout. "
                        "Open %s manually once it is ready.",
                        url,
                    )

        return proc, url
    except FileNotFoundError as exc:
        raise RuntimeError("TensorBoard not found. Install with: pip install tensorboard") from exc
    except Exception as exc:
        raise RuntimeError(f"Failed to launch TensorBoard: {exc}") from exc


class TensorBoardWriter:
    """Thin wrapper around TensorBoard SummaryWriter.

    Lazily imports tensorboard to avoid startup overhead.
    """

    def __init__(self, log_dir: str) -> None:
        self._log_dir = log_dir
        self._writer: Any = None

    def _ensure_writer(self) -> Any:
        """Lazily create the SummaryWriter."""
        if self._writer is None:
            try:
                from torch.utils.tensorboard import SummaryWriter
            except ImportError:
                logger.warning(
                    "tensorboard not installed. Install with: pip install forgeml[monitoring]"
                )
                return None

            Path(self._log_dir).mkdir(parents=True, exist_ok=True)
            self._writer = SummaryWriter(log_dir=self._log_dir)

        return self._writer

    def add_scalar(self, tag: str, value: float, step: int) -> None:
        """Log a scalar value."""
        writer = self._ensure_writer()
        if writer:
            writer.add_scalar(tag, value, step)

    def add_scalars(self, main_tag: str, values: dict[str, float], step: int) -> None:
        """Log multiple scalar values."""
        writer = self._ensure_writer()
        if writer:
            writer.add_scalars(main_tag, values, step)

    def flush(self) -> None:
        """Flush pending events to disk."""
        if self._writer:
            self._writer.flush()

    def close(self) -> None:
        """Close the writer."""
        if self._writer:
            self._writer.close()
            self._writer = None
