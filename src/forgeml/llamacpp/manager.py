"""LlamaCppManager — binary download, installation, and lifecycle management."""

from __future__ import annotations

import hashlib
import logging
import re
import zipfile
from pathlib import Path
from typing import IO

from forgeml.exceptions import LlamaCppError
from forgeml.utils.paths import ensure_dir, get_forgeml_home
from forgeml.utils.platform import detect_arch, detect_os

logger = logging.getLogger(__name__)

# Binary names expected from llama.cpp releases
LLAMA_BINARIES = [
    "llama-quantize",
    "llama-cli",
    "llama-server",
]

# Shared library extensions to extract alongside binaries (CUDA DLLs, etc.)
_SHARED_LIB_EXTENSIONS = {".dll", ".so", ".dylib"}

# GitHub release URL pattern (repo moved from ggerganov to ggml-org)
RELEASE_URL_TEMPLATE = (
    "https://github.com/ggml-org/llama.cpp/releases/download/{version}/{asset_name}"
)

# Checksums URL pattern (SHA256SUMS file in releases)
CHECKSUMS_URL_TEMPLATE = (
    "https://github.com/ggml-org/llama.cpp/releases/download/{version}/SHA256SUMS"
)

# Convert script URL pattern (raw GitHub source)
CONVERT_SCRIPT_URL_TEMPLATE = (
    "https://raw.githubusercontent.com/ggml-org/llama.cpp/{version}/convert_hf_to_gguf.py"
)

# Safe path pattern for user-supplied paths
_SAFE_PATH_RE = re.compile(r"^[a-zA-Z0-9_\-./\\:]+$")


def _validate_path(path: str) -> None:
    """Validate a user-supplied path against safe characters.

    Raises:
        LlamaCppError: If the path contains invalid characters.
    """
    if not _SAFE_PATH_RE.match(path):
        raise LlamaCppError(
            f"Path contains invalid characters: '{path}'. "
            "Only alphanumeric, underscore, hyphen, dot, slash, and backslash are allowed."
        )


def _get_asset_name(platform: str, arch: str, gpu_backend: str, version: str) -> str:
    """Build the expected release asset filename for the given platform/GPU.

    Asset naming follows the ggml-org/llama.cpp release convention (b8000+).

    Args:
        platform: Operating system ("windows", "linux", "darwin").
        arch: CPU architecture ("x86_64", "arm64").
        gpu_backend: GPU backend ("cuda", "metal", "cpu").
        version: Release version tag (e.g., "b8189").

    Returns:
        The expected asset filename (e.g., "llama-b8189-bin-win-cuda-13.1-x64.zip").
    """
    if platform == "windows":
        arch_tag = "x64" if arch == "x86_64" else "arm64"
        if gpu_backend == "cuda":
            return f"llama-{version}-bin-win-cuda-13.1-{arch_tag}.zip"
        return f"llama-{version}-bin-win-cpu-{arch_tag}.zip"
    elif platform == "darwin":
        arch_tag = "arm64" if arch == "arm64" else "x64"
        return f"llama-{version}-bin-macos-{arch_tag}.tar.gz"
    else:  # linux
        arch_tag = "x64" if arch == "x86_64" else "aarch64"
        return f"llama-{version}-bin-ubuntu-{arch_tag}.tar.gz"


def _detect_gpu_backend() -> str:
    """Detect the appropriate GPU backend for the current platform.

    Returns:
        One of "cuda", "metal", or "cpu".
    """
    os_name = detect_os()

    if os_name == "darwin":
        arch = detect_arch()
        if arch == "arm64":
            return "metal"
        return "cpu"

    # Check for NVIDIA GPU via nvidia-smi (lightweight, no torch import)
    from forgeml.utils.platform import detect_gpu

    gpu_available, _ = detect_gpu()
    if gpu_available:
        return "cuda"

    return "cpu"


def _compute_sha256(file_path: Path) -> str:
    """Compute SHA256 hash of a file.

    Args:
        file_path: Path to the file to hash.

    Returns:
        Hex digest string.
    """
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def _verify_checksum(file_path: Path, expected_hash: str) -> bool:
    """Verify a file's SHA256 checksum.

    Args:
        file_path: Path to the file to verify.
        expected_hash: Expected SHA256 hex digest.

    Returns:
        True if checksum matches.
    """
    actual = _compute_sha256(file_path)
    return actual.lower() == expected_hash.lower()


class LlamaCppManager:
    """Manages llama.cpp binary installation and lifecycle.

    Binaries are cached in ~/.forgeml/llama.cpp/bin/ and downloaded
    from GitHub releases as pre-built packages.
    """

    def __init__(
        self,
        version: str = "b8189",
        gpu_backend: str | None = None,
    ) -> None:
        """Initialize the manager.

        Args:
            version: llama.cpp release version tag.
            gpu_backend: GPU backend override ("cuda", "metal", "cpu").
                If None, auto-detected.
        """
        self._version = version
        self._platform = detect_os()
        self._arch = detect_arch()
        self._gpu_backend = gpu_backend or _detect_gpu_backend()
        self._bin_dir = self._get_bin_dir()

    @property
    def version(self) -> str:
        """Return the configured version."""
        return self._version

    @property
    def platform(self) -> str:
        """Return the detected platform."""
        return self._platform

    @property
    def gpu_backend(self) -> str:
        """Return the GPU backend."""
        return self._gpu_backend

    @property
    def bin_dir(self) -> Path:
        """Return the binary cache directory."""
        return self._bin_dir

    def _get_bin_dir(self) -> Path:
        """Compute the binary directory path."""
        home = get_forgeml_home()
        return Path(home) / "llama.cpp" / "bin" / self._version

    def is_installed(self) -> bool:
        """Check if llama.cpp binaries are already installed.

        Returns:
            True if the quantize binary exists in the cache directory.
        """
        quantize_path = self.get_binary_path("llama-quantize")
        return quantize_path.exists()

    def get_binary_path(self, name: str) -> Path:
        """Return the path to a specific llama.cpp binary.

        Args:
            name: Binary name (e.g., "llama-quantize", "llama-cli", "llama-server").

        Returns:
            Full path to the binary.

        Raises:
            LlamaCppError: If the binary name is not recognized.
        """
        if name not in LLAMA_BINARIES:
            raise LlamaCppError(
                f"Unknown llama.cpp binary: '{name}'. Known binaries: {', '.join(LLAMA_BINARIES)}"
            )
        suffix = ".exe" if self._platform == "windows" else ""
        return self._bin_dir / f"{name}{suffix}"

    def ensure_installed(self) -> Path:
        """Ensure binaries are installed, returning the bin directory.

        This is the main entry point. It checks if binaries exist and
        raises an error if they don't (caller should prompt user for consent
        before calling download_binaries).

        Returns:
            Path to the bin directory with installed binaries.

        Raises:
            LlamaCppError: If binaries are not installed.
        """
        if self.is_installed():
            return self._bin_dir

        raise LlamaCppError(
            f"llama.cpp binaries not found at {self._bin_dir}.\n"
            "Run with --install-llamacpp to download them.\n"
            "Alternatively, install via: winget install llama.cpp (Windows) "
            "or see https://github.com/ggml-org/llama.cpp/blob/master/docs/install.md\n"
            f"Platform: {self._platform}/{self._arch}, GPU: {self._gpu_backend}"
        )

    def get_download_url(self) -> str:
        """Build the download URL for the current platform configuration.

        Returns:
            Full URL to the release asset.
        """
        asset_name = _get_asset_name(self._platform, self._arch, self._gpu_backend, self._version)
        return RELEASE_URL_TEMPLATE.format(version=self._version, asset_name=asset_name)

    def get_checksums_url(self) -> str:
        """Build the URL for the SHA256SUMS file.

        Returns:
            Full URL to the checksums file.
        """
        return CHECKSUMS_URL_TEMPLATE.format(version=self._version)

    def download_convert_script(self) -> Path:
        """Download convert_hf_to_gguf.py from GitHub source.

        The script is stored alongside the llama.cpp binaries in the
        version-specific bin directory.

        Returns:
            Path to the downloaded convert script.

        Raises:
            LlamaCppError: If the download fails.
        """
        import urllib.request

        script_path = self._bin_dir / "convert_hf_to_gguf.py"
        if script_path.is_file():
            return script_path

        url = CONVERT_SCRIPT_URL_TEMPLATE.format(version=self._version)

        logger.info("Downloading convert_hf_to_gguf.py from %s", url)
        ensure_dir(self._bin_dir)
        try:
            urllib.request.urlretrieve(url, script_path)  # noqa: S310
        except Exception as exc:
            raise LlamaCppError(f"Failed to download convert script: {exc}") from exc

        return script_path

    def download_binaries(
        self,
        *,
        progress_callback: object | None = None,
    ) -> Path:
        """Download and extract llama.cpp binaries from GitHub releases.

        Args:
            progress_callback: Optional callable for progress updates (not used yet).

        Returns:
            Path to the bin directory with extracted binaries.

        Raises:
            LlamaCppError: If download, extraction, or verification fails.
        """
        import os
        import sys
        import tempfile
        import time

        url = self.get_download_url()
        bin_dir = ensure_dir(self._bin_dir)

        # Use mkstemp instead of NamedTemporaryFile to avoid Windows file
        # locking issues — NamedTemporaryFile keeps the handle open, which
        # prevents other processes (and zipfile) from accessing the file.
        asset_name = _get_asset_name(
            self._platform, self._arch, self._gpu_backend, self._version
        )
        suffix = ".tar.gz" if asset_name.endswith(".tar.gz") else ".zip"
        fd, tmp_path_str = tempfile.mkstemp(suffix=suffix)
        tmp_path = Path(tmp_path_str)

        try:
            # Download to the temp file
            try:
                with os.fdopen(fd, "wb") as tmp:
                    _download_file(url, tmp)
            except Exception as exc:
                tmp_path.unlink(missing_ok=True)
                raise LlamaCppError(
                    f"Failed to download llama.cpp binaries from {url}: {exc}"
                ) from exc

            # On Windows, give antivirus scanners a moment to release the file
            if sys.platform == "win32":
                time.sleep(0.5)

            # Try to fetch and verify checksums
            try:
                checksums = _fetch_checksums(self.get_checksums_url())
                asset_name = _get_asset_name(
                    self._platform, self._arch, self._gpu_backend, self._version
                )
                if asset_name in checksums:
                    if not _verify_checksum(tmp_path, checksums[asset_name]):
                        raise LlamaCppError(
                            f"Checksum verification failed for {asset_name}. "
                            "The download may be corrupted."
                        )
            except LlamaCppError:
                raise
            except Exception:
                # Checksums file not available — proceed without verification
                pass

            # Extract archive (zip or tar.gz)
            try:
                _extract_archive(tmp_path, bin_dir, self._platform)
            except Exception as exc:
                raise LlamaCppError(f"Failed to extract llama.cpp binaries: {exc}") from exc

        except LlamaCppError:
            raise
        except Exception as exc:
            raise LlamaCppError(f"Unexpected error during binary installation: {exc}") from exc
        finally:
            tmp_path.unlink(missing_ok=True)

        # Verify the key binary exists after extraction
        if not self.is_installed():
            raise LlamaCppError(
                f"Installation completed but llama-quantize not found in {bin_dir}. "
                "The release archive may have a different structure than expected."
            )

        # Also download the convert script (best-effort)
        try:
            self.download_convert_script()
        except Exception as exc:
            logger.warning("Could not download convert script: %s", exc)

        return bin_dir

    def verify_binary_runnable(self, binary_name: str = "llama-quantize") -> bool:
        """Check whether a binary can actually start (catches missing DLL errors).

        Args:
            binary_name: Binary to test.

        Returns:
            True if the binary executes successfully, False if it fails
            (e.g. exit code 3221225781 = Windows STATUS_DLL_NOT_FOUND).
        """
        import subprocess

        binary_path = self.get_binary_path(binary_name)
        if not binary_path.exists():
            return False
        try:
            result = subprocess.run(
                [str(binary_path), "--help"],
                capture_output=True,
                timeout=15,
            )
            # 3221225781 = 0xC0000135 = STATUS_DLL_NOT_FOUND on Windows
            if result.returncode == 3221225781:
                return False
            return True
        except (OSError, subprocess.TimeoutExpired):
            return False

    def reinstall_cpu_fallback(self) -> Path:
        """Re-download binaries using CPU backend as fallback for missing DLLs.

        Clears the current binary directory and downloads CPU-only binaries.

        Returns:
            Path to the bin directory with CPU binaries.
        """
        import shutil

        if self._bin_dir.exists():
            shutil.rmtree(self._bin_dir)
        self._gpu_backend = "cpu"
        return self.download_binaries()


def _download_file(url: str, dest: IO[bytes]) -> None:
    """Download a file from a URL to a file object.

    Args:
        url: URL to download from.
        dest: Writable file object.
    """
    import urllib.request

    with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310
        while True:
            chunk = response.read(8192)
            if not chunk:
                break
            dest.write(chunk)
    dest.flush()


def _fetch_checksums(url: str) -> dict[str, str]:
    """Fetch and parse a SHA256SUMS file from a URL.

    Args:
        url: URL to the SHA256SUMS file.

    Returns:
        Dict mapping filename to sha256 hex digest.
    """
    import urllib.request

    with urllib.request.urlopen(url, timeout=30) as response:  # noqa: S310
        content = response.read().decode("utf-8")

    checksums: dict[str, str] = {}
    for line in content.strip().splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            hash_val, filename = parts
            # Handle both "hash  filename" and "hash *filename" formats
            filename = filename.lstrip("*").strip()
            checksums[filename] = hash_val
    return checksums


def _extract_archive(archive_path: Path, dest_dir: Path, platform: str) -> None:
    """Extract binaries from a zip or tar.gz archive.

    Args:
        archive_path: Path to the archive file (.zip or .tar.gz).
        dest_dir: Directory to extract binaries to.
        platform: Operating system for executable detection.
    """
    name = archive_path.name.lower()
    if name.endswith(".tar.gz") or name.endswith(".tgz"):
        _extract_tarball(archive_path, dest_dir, platform)
    else:
        _extract_zip(archive_path, dest_dir, platform)


def _extract_zip(zip_path: Path, dest_dir: Path, platform: str) -> None:
    """Extract binaries from a zip archive.

    Args:
        zip_path: Path to the zip file.
        dest_dir: Directory to extract binaries to.
        platform: Operating system for executable detection.
    """
    import stat

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            # Extract to flat directory, stripping any subdirectory structure
            filename = Path(info.filename).name
            if not filename:
                continue
            # Only extract binary files and shared libraries we care about
            is_binary = any(filename.startswith(name) for name in LLAMA_BINARIES)
            is_shared_lib = Path(filename).suffix.lower() in _SHARED_LIB_EXTENSIONS
            if not (is_binary or is_shared_lib):
                continue
            dest_path = dest_dir / filename
            with zf.open(info) as src, open(dest_path, "wb") as dst:
                while True:
                    chunk = src.read(8192)
                    if not chunk:
                        break
                    dst.write(chunk)
            # Make binaries executable on Unix
            if platform != "windows":
                dest_path.chmod(dest_path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP)


def _extract_tarball(tar_path: Path, dest_dir: Path, platform: str) -> None:
    """Extract binaries from a tar.gz archive.

    Args:
        tar_path: Path to the tar.gz file.
        dest_dir: Directory to extract binaries to.
        platform: Operating system for executable detection.
    """
    import stat
    import tarfile

    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            filename = Path(member.name).name
            if not filename:
                continue
            is_binary = any(filename.startswith(name) for name in LLAMA_BINARIES)
            is_shared_lib = Path(filename).suffix.lower() in _SHARED_LIB_EXTENSIONS
            if not (is_binary or is_shared_lib):
                continue
            dest_path = dest_dir / filename
            src = tf.extractfile(member)
            if src is None:
                continue
            with open(dest_path, "wb") as dst:
                while True:
                    chunk = src.read(8192)
                    if not chunk:
                        break
                    dst.write(chunk)
            src.close()
            # Make binaries executable on Unix
            if platform != "windows":
                dest_path.chmod(dest_path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP)
