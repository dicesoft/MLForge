"""GGUF conversion and quantization — wraps llama.cpp tools via subprocess."""

from __future__ import annotations

import os
import re
import shutil
import signal
import tempfile
import time
from pathlib import Path

from forgeml.exceptions import LlamaCppError
from forgeml.llamacpp.types import ConvertResult, QuantType
from forgeml.utils.subprocess import safe_run

# Safe path pattern
_SAFE_PATH_RE = re.compile(r"^[a-zA-Z0-9_\-./\\:]+$")

# Minimum free space margin (500 MB)
_MIN_FREE_SPACE_MARGIN = 500 * 1024 * 1024


def _validate_path(path: str) -> None:
    """Validate a path against safe characters.

    Raises:
        LlamaCppError: If the path contains invalid characters.
    """
    if not _SAFE_PATH_RE.match(str(path)):
        raise LlamaCppError(
            f"Path contains invalid characters: '{path}'. "
            "Only alphanumeric, underscore, hyphen, dot, slash, and backslash are allowed."
        )


def _estimate_model_size(model_path: Path) -> int:
    """Estimate the total size of a model directory in bytes.

    Args:
        model_path: Path to the model directory.

    Returns:
        Total size in bytes.
    """
    total = 0
    if model_path.is_file():
        return model_path.stat().st_size
    for f in model_path.rglob("*"):
        if f.is_file():
            total += f.stat().st_size
    return total


def _check_disk_space(output_path: Path, required_bytes: int) -> None:
    """Check if sufficient disk space is available for the output.

    Args:
        output_path: Target output path (used to determine the disk).
        required_bytes: Estimated bytes needed.

    Raises:
        LlamaCppError: If insufficient disk space is available.
    """
    # Get the parent directory that exists
    check_path = output_path.parent
    while not check_path.exists() and check_path.parent != check_path:
        check_path = check_path.parent

    try:
        usage = shutil.disk_usage(check_path)
        free_bytes = usage.free
    except OSError:
        return  # Can't check — proceed anyway

    needed = required_bytes + _MIN_FREE_SPACE_MARGIN
    if free_bytes < needed:
        free_gb = free_bytes / (1024**3)
        needed_gb = needed / (1024**3)
        raise LlamaCppError(
            f"Insufficient disk space. Need ~{needed_gb:.1f} GB, "
            f"but only {free_gb:.1f} GB available at {check_path}."
        )


def get_free_space_gb(path: Path) -> float:
    """Get free disk space in GB for the disk containing the given path.

    Args:
        path: Any path on the target disk.

    Returns:
        Free space in gigabytes.
    """
    check_path = path.parent if not path.exists() else path
    while not check_path.exists() and check_path.parent != check_path:
        check_path = check_path.parent
    try:
        usage = shutil.disk_usage(check_path)
        return usage.free / (1024**3)
    except OSError:
        return -1.0


def convert_to_gguf(
    model_path: Path,
    output_path: Path,
    output_type: str = "f16",
    *,
    convert_script: Path | None = None,
    python_executable: str | None = None,
) -> ConvertResult:
    """Convert a Hugging Face model to GGUF format.

    Wraps convert_hf_to_gguf.py via subprocess with argument list (never shell=True).

    Args:
        model_path: Path to the Hugging Face model directory.
        output_path: Path for the output GGUF file.
        output_type: Output type (f16, bf16, q8_0). Defaults to "f16".
        convert_script: Path to convert_hf_to_gguf.py. If None, uses the
            bundled script from the llama.cpp installation.
        python_executable: Python executable to use for running the script.
            Defaults to ``sys.executable`` (the current venv Python).

    Returns:
        ConvertResult with output path, file size, and duration.

    Raises:
        LlamaCppError: If conversion fails.
    """
    import importlib.util
    import sys

    if python_executable is None:
        python_executable = sys.executable

    _convert_required = [("gguf", "gguf"), ("sentencepiece", "sentencepiece")]
    missing = [pip for mod, pip in _convert_required if importlib.util.find_spec(mod) is None]
    if missing:
        raise LlamaCppError(
            f"Missing Python packages required for GGUF conversion: {', '.join(missing)}\n"
            f"Install them with: pip install {' '.join(missing)}\n"
            "Or install the full llamacpp extra: pip install forgeml[llamacpp]"
        )

    model_path = Path(model_path).resolve()
    output_path = Path(output_path).resolve()

    # Validate paths
    _validate_path(str(model_path))
    _validate_path(str(output_path))

    # Validate model path exists
    if not model_path.exists():
        raise LlamaCppError(f"Model path does not exist: {model_path}")
    if not model_path.is_dir():
        raise LlamaCppError(f"Model path is not a directory: {model_path}")

    # Validate output type
    valid_output_types = {"f16", "bf16", "f32", "q8_0"}
    if output_type.lower() not in valid_output_types:
        raise LlamaCppError(
            f"Invalid output type: '{output_type}'. "
            f"Valid types: {', '.join(sorted(valid_output_types))}"
        )

    # Check disk space (estimate ~2x model size for conversion)
    model_size = _estimate_model_size(model_path)
    _check_disk_space(output_path, model_size * 2)

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Determine convert script path
    if convert_script is None:
        raise LlamaCppError(
            "convert_hf_to_gguf.py script path not provided. "
            "Ensure llama.cpp is installed with --install-llamacpp."
        )

    if not convert_script.exists():
        raise LlamaCppError(f"Convert script not found: {convert_script}")

    # Build command
    cmd = [
        python_executable,
        str(convert_script),
        str(model_path),
        "--outfile",
        str(output_path),
        "--outtype",
        output_type.lower(),
    ]

    start_time = time.monotonic()

    try:
        safe_run(cmd, timeout=3600)  # 1 hour timeout for large models
    except Exception as exc:
        # Clean up partial output
        output_path.unlink(missing_ok=True)
        raise LlamaCppError(f"GGUF conversion failed: {exc}") from exc

    duration = time.monotonic() - start_time

    if not output_path.exists():
        raise LlamaCppError(f"Conversion completed but output file not found: {output_path}")

    file_size = output_path.stat().st_size
    return ConvertResult(output_path=output_path, file_size=file_size, duration=duration)


def quantize_gguf(
    input_path: Path,
    output_path: Path,
    quant_type: QuantType,
    *,
    quantize_binary: Path | None = None,
) -> ConvertResult:
    """Quantize a GGUF file to a specified quantization type.

    Wraps the llama-quantize binary via subprocess argument list.
    Uses atomic file operations: writes to a temp file and renames on success.
    Cleans up partial files on failure or interrupt.

    Args:
        input_path: Path to the input GGUF file.
        output_path: Path for the output quantized GGUF file.
        quant_type: Target quantization type.
        quantize_binary: Path to the llama-quantize binary.

    Returns:
        ConvertResult with output path, file size, and duration.

    Raises:
        LlamaCppError: If quantization fails.
    """
    input_path = Path(input_path).resolve()
    output_path = Path(output_path).resolve()

    # Validate paths
    _validate_path(str(input_path))
    _validate_path(str(output_path))

    # Validate input exists
    if not input_path.exists():
        raise LlamaCppError(f"Input GGUF file does not exist: {input_path}")
    if not input_path.is_file():
        raise LlamaCppError(f"Input path is not a file: {input_path}")

    # Validate binary
    if quantize_binary is None:
        raise LlamaCppError(
            "llama-quantize binary path not provided. "
            "Ensure llama.cpp is installed with --install-llamacpp."
        )
    if not quantize_binary.exists():
        raise LlamaCppError(f"llama-quantize binary not found: {quantize_binary}")

    # Estimate output size and check disk space
    input_size = input_path.stat().st_size
    estimated_output = int(input_size * quant_type.size_ratio / 0.5)  # ratio is vs F32
    _check_disk_space(output_path, estimated_output)

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Use a temp file for atomic write
    temp_dir = output_path.parent
    temp_fd, temp_path_str = tempfile.mkstemp(
        suffix=".gguf.tmp",
        dir=str(temp_dir),
    )
    os.close(temp_fd)
    temp_path = Path(temp_path_str)

    # Set up signal handler for cleanup on interrupt
    original_sigint = signal.getsignal(signal.SIGINT)
    cleanup_needed = True

    def _cleanup_handler(signum: int, frame: object) -> None:
        temp_path.unlink(missing_ok=True)
        # Re-raise the signal with original handler
        signal.signal(signal.SIGINT, original_sigint)
        if callable(original_sigint):
            original_sigint(signum, frame)

    signal.signal(signal.SIGINT, _cleanup_handler)

    # Build command: llama-quantize input_path temp_path quant_type
    cmd = [
        str(quantize_binary),
        str(input_path),
        str(temp_path),
        quant_type.type_name.upper(),
    ]

    start_time = time.monotonic()

    try:
        safe_run(cmd, timeout=7200)  # 2 hour timeout for large models

        # Atomic rename from temp to final destination
        if output_path.exists():
            output_path.unlink()
        temp_path.rename(output_path)
        cleanup_needed = False

    except Exception as exc:
        temp_path.unlink(missing_ok=True)
        raise LlamaCppError(f"GGUF quantization failed: {exc}") from exc
    finally:
        # Restore original signal handler
        signal.signal(signal.SIGINT, original_sigint)
        if cleanup_needed:
            temp_path.unlink(missing_ok=True)

    duration = time.monotonic() - start_time

    if not output_path.exists():
        raise LlamaCppError(f"Quantization completed but output file not found: {output_path}")

    file_size = output_path.stat().st_size
    return ConvertResult(output_path=output_path, file_size=file_size, duration=duration)


def estimate_quantized_size(input_size: int, quant_type: QuantType) -> int:
    """Estimate the output size after quantization.

    Args:
        input_size: Size of the input GGUF file in bytes.
        quant_type: Target quantization type.

    Returns:
        Estimated output size in bytes.
    """
    # Input is typically F16 (ratio=0.5), output is the target ratio
    # Estimate: output = input * (target_ratio / 0.5)
    return int(input_size * quant_type.size_ratio / 0.5)
