"""forge convert commands — GGUF conversion and quantization."""

from __future__ import annotations

from pathlib import Path

import typer

from forgeml.cli._error_handler import handle_errors

convert_app = typer.Typer(
    name="convert",
    help="Convert models to GGUF, ONNX, and other formats.",
    no_args_is_help=True,
)


@convert_app.command("gguf")
@handle_errors
def convert_gguf(
    model: str = typer.Option(
        ...,
        "--model",
        "-m",
        help="Path to Hugging Face model directory.",
    ),
    output: str | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Output path for the GGUF file (defaults to <model>.gguf).",
    ),
    output_type: str = typer.Option(
        "f16",
        "--type",
        "-t",
        help="Output type: f16, bf16, f32, q8_0.",
    ),
    install_llamacpp: bool = typer.Option(
        False,
        "--install-llamacpp",
        help="Download llama.cpp binaries if not installed.",
    ),
    auto_merge: bool = typer.Option(
        False,
        "--auto-merge",
        help="Auto-merge LoRA adapter before GGUF conversion.",
    ),
    keep_merged: bool = typer.Option(
        False,
        "--keep-merged",
        help="Keep the merged model directory after conversion.",
    ),
    gpu_backend: str = typer.Option(
        "auto",
        "--gpu-backend",
        help="GPU backend for llama.cpp binaries (auto/cuda/cpu/metal).",
    ),
) -> None:
    """Convert a Hugging Face model to GGUF format.

    Requires the convert_hf_to_gguf.py script from llama.cpp.
    """
    from forgeml.cli.console import console, error, info, success, warning
    from forgeml.llamacpp.converter import convert_to_gguf, get_free_space_gb

    model_path = Path(model).resolve()
    if not model_path.exists():
        error(f"Model path does not exist: {model_path}")
        raise typer.Exit(code=6)

    if not model_path.is_dir():
        error(f"Model path is not a directory: {model_path}")
        raise typer.Exit(code=6)

    # Determine output path
    if output is None:
        output_path = model_path.parent / f"{model_path.name}.gguf"
    else:
        output_path = Path(output).resolve()

    # Show disk space info
    free_gb = get_free_space_gb(output_path)
    if 0 < free_gb < 20:
        warning(f"Low disk space: {free_gb:.1f} GB free. Conversion may require significant space.")

    info(f"Converting model: {model_path}")
    info(f"Output: {output_path}")
    info(f"Output type: {output_type}")

    # Get llama.cpp manager for convert script
    from forgeml.llamacpp.manager import LlamaCppManager

    manager = LlamaCppManager(gpu_backend=gpu_backend if gpu_backend != "auto" else None)

    if not manager.is_installed():
        if install_llamacpp:
            info("Downloading llama.cpp binaries...")
            try:
                manager.download_binaries()
                success("llama.cpp binaries installed.")
            except Exception as exc:
                error(f"Failed to install llama.cpp: {exc}")
                raise typer.Exit(code=6) from None

            # Auto-install conversion dependencies if missing
            import importlib.util
            import subprocess
            import sys

            _convert_deps = [("gguf", "gguf"), ("sentencepiece", "sentencepiece")]
            for module_name, pip_name in _convert_deps:
                if importlib.util.find_spec(module_name) is None:
                    info(f"Installing {pip_name} Python package...")
                    try:
                        subprocess.run(
                            [sys.executable, "-m", "pip", "install", pip_name],
                            check=True,
                            capture_output=True,
                            text=True,
                        )
                        success(f"{pip_name} package installed.")
                    except Exception as pip_exc:
                        warning(f"Could not auto-install {pip_name}: {pip_exc}")
                        warning(f"Install manually: pip install {pip_name}")
        else:
            error("llama.cpp binaries not installed. Run with --install-llamacpp to download them.")
            raise typer.Exit(code=6)

    # Verify binaries can actually run (catches missing CUDA DLLs)
    if not manager.verify_binary_runnable():
        if gpu_backend == "auto":
            warning("CUDA binaries failed to load (missing DLLs). Falling back to CPU binaries...")
            try:
                manager.reinstall_cpu_fallback()
                success("CPU fallback binaries installed.")
            except Exception as fb_exc:
                error(f"CPU fallback also failed: {fb_exc}")
                raise typer.Exit(code=6) from None
        else:
            error(
                f"llama.cpp {gpu_backend} binaries failed to load. "
                "Required DLLs may be missing.\n"
                "Try: forge convert gguf --gpu-backend cpu ..."
            )
            raise typer.Exit(code=6)

    # Look for convert script — download if missing
    convert_script = manager.bin_dir / "convert_hf_to_gguf.py"
    if not convert_script.exists():
        # Try parent directory (legacy layout)
        alt_script = manager.bin_dir.parent / "convert_hf_to_gguf.py"
        if alt_script.exists():
            convert_script = alt_script
        else:
            # Download the script explicitly
            info("Downloading convert script (convert_hf_to_gguf.py)...")
            try:
                convert_script = manager.download_convert_script()
                success("Convert script downloaded.")
            except Exception as exc:
                error(
                    f"Could not download convert script: {exc}\n"
                    "Install the 'gguf' package and script manually:\n"
                    "  pip install gguf\n"
                    "  Download from: https://github.com/ggml-org/llama.cpp"
                )
                raise typer.Exit(code=6) from None

    # Detect adapter-only directories (no full model weights)
    merged_path = None
    adapter_config = model_path / "adapter_config.json"
    has_model_weights = any(model_path.glob("model*.safetensors")) or any(
        model_path.glob("pytorch_model*.bin")
    )
    if adapter_config.exists() and not has_model_weights:
        from forgeml.utils.lora_merge import read_adapter_base_model

        base = read_adapter_base_model(model_path) or "unknown"

        if auto_merge:
            from forgeml.utils.lora_merge import merge_lora_adapter

            info(f"Detected LoRA adapter (base: {base})")
            info("Auto-merging adapter with base model...")
            info("(will automatically retry on CPU if GPU runs out of memory)")
            merged_path = model_path.parent / f"{model_path.name}_merged"
            try:
                merge_lora_adapter(adapter_path=model_path, output_path=merged_path)
            except Exception as exc:
                error(f"LoRA merge failed: {exc}")
                raise typer.Exit(code=6) from None
            success("LoRA adapter merged successfully.")
            model_path = merged_path
        else:
            error(
                f"This directory contains a LoRA adapter (base: {base}), "
                "not a full model.\n"
                "GGUF conversion requires merged model weights.\n\n"
                "Auto-merge with:\n"
                f"  forge convert gguf --model {model_path} --auto-merge\n\n"
                "Or merge separately:\n"
                f"  forge convert merge-lora --adapter {model_path}"
            )
            raise typer.Exit(code=6)

    console.print()
    with console.status("[cyan]Converting to GGUF...[/cyan]"):
        try:
            result = convert_to_gguf(
                model_path=model_path,
                output_path=output_path,
                output_type=output_type,
                convert_script=convert_script,
            )
        except Exception as exc:
            error(f"Conversion failed: {exc}")
            raise typer.Exit(code=6) from None

    file_size_mb = result.file_size / (1024**2)
    console.print()
    success(f"GGUF file created: {result.output_path}")
    info(f"Size: {file_size_mb:.1f} MB")
    info(f"Duration: {result.duration:.1f}s")

    # Next steps
    console.print()
    console.print("[bold]Next steps:[/bold]")
    console.print(
        f"  Quantize:  [cyan]forge convert quantize --input {result.output_path} "
        f"--quant q4_k_m[/cyan]"
    )

    # Cleanup merged model directory if it was auto-created
    if merged_path is not None:
        if not keep_merged:
            import shutil

            shutil.rmtree(merged_path, ignore_errors=True)
            info(f"Cleaned up merged model directory: {merged_path}")
        else:
            info(f"Merged model kept at: {merged_path}")


@convert_app.command("quantize")
@handle_errors
def convert_quantize(
    input_file: str = typer.Option(
        ...,
        "--input",
        "-i",
        help="Path to input GGUF file.",
    ),
    output: str | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Output path for quantized GGUF file.",
    ),
    quant: str = typer.Option(
        ...,
        "--quant",
        "-q",
        help="Quantization type (e.g., q4_k_m, q5_k_m, q8_0).",
    ),
    install_llamacpp: bool = typer.Option(
        False,
        "--install-llamacpp",
        help="Download llama.cpp binaries if not installed.",
    ),
    gpu_backend: str = typer.Option(
        "auto",
        "--gpu-backend",
        help="GPU backend for llama.cpp binaries (auto/cuda/cpu/metal).",
    ),
) -> None:
    """Quantize a GGUF file to a smaller quantization type.

    Requires the llama-quantize binary from llama.cpp.
    """
    from forgeml.cli.console import console, error, info, success, warning
    from forgeml.llamacpp.converter import estimate_quantized_size, get_free_space_gb, quantize_gguf
    from forgeml.llamacpp.types import QuantType

    input_path = Path(input_file).resolve()
    if not input_path.exists():
        error(f"Input file does not exist: {input_path}")
        raise typer.Exit(code=6)

    if not input_path.is_file():
        error(f"Input path is not a file: {input_path}")
        raise typer.Exit(code=6)

    # Parse quant type
    try:
        quant_type = QuantType.from_string(quant)
    except ValueError as exc:
        error(str(exc))
        raise typer.Exit(code=6) from None

    # Determine output path
    if output is None:
        stem = input_path.stem
        # Remove existing quant suffix if present (e.g., model-f16 -> model)
        for qt in QuantType.list_all():
            suffix = f"-{qt.type_name}"
            if stem.lower().endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        output_path = input_path.parent / f"{stem}-{quant_type.type_name}.gguf"
    else:
        output_path = Path(output).resolve()

    # Show size estimate
    input_size = input_path.stat().st_size
    estimated_size = estimate_quantized_size(input_size, quant_type)
    input_size_gb = input_size / (1024**3)
    estimated_size_gb = estimated_size / (1024**3)

    info(f"Input: {input_path} ({input_size_gb:.2f} GB)")
    info(f"Output: {output_path}")
    info(f"Quantization: {quant_type.type_name} ({quant_type.description})")
    info(f"Estimated output size: {estimated_size_gb:.2f} GB")

    # Disk space warning
    free_gb = get_free_space_gb(output_path)
    if 0 < free_gb < estimated_size_gb * 1.5:
        warning(
            f"Low disk space: {free_gb:.1f} GB free, estimated output ~{estimated_size_gb:.2f} GB."
        )

    # Get llama.cpp manager
    from forgeml.llamacpp.manager import LlamaCppManager

    manager = LlamaCppManager(gpu_backend=gpu_backend if gpu_backend != "auto" else None)

    if not manager.is_installed():
        if install_llamacpp:
            info("Downloading llama.cpp binaries...")
            try:
                manager.download_binaries()
                success("llama.cpp binaries installed.")
            except Exception as exc:
                error(f"Failed to install llama.cpp: {exc}")
                raise typer.Exit(code=6) from None
        else:
            error("llama.cpp binaries not installed. Run with --install-llamacpp to download them.")
            raise typer.Exit(code=6)

    # Verify binaries can actually run (catches missing CUDA DLLs)
    if not manager.verify_binary_runnable():
        if gpu_backend == "auto":
            warning("CUDA binaries failed to load (missing DLLs). Falling back to CPU binaries...")
            try:
                manager.reinstall_cpu_fallback()
                success("CPU fallback binaries installed.")
            except Exception as fb_exc:
                error(f"CPU fallback also failed: {fb_exc}")
                raise typer.Exit(code=6) from None
        else:
            error(
                f"llama.cpp {gpu_backend} binaries failed to load. "
                "Required DLLs may be missing.\n"
                "Try: forge convert quantize --gpu-backend cpu ..."
            )
            raise typer.Exit(code=6)

    quantize_binary = manager.get_binary_path("llama-quantize")

    console.print()
    with console.status(f"[cyan]Quantizing to {quant_type.type_name}...[/cyan]"):
        try:
            result = quantize_gguf(
                input_path=input_path,
                output_path=output_path,
                quant_type=quant_type,
                quantize_binary=quantize_binary,
            )
        except Exception as exc:
            error(f"Quantization failed: {exc}")
            raise typer.Exit(code=6) from None

    file_size_mb = result.file_size / (1024**2)
    console.print()
    success(f"Quantized GGUF created: {result.output_path}")
    info(f"Size: {file_size_mb:.1f} MB")
    info(f"Duration: {result.duration:.1f}s")

    # Next steps
    console.print()
    console.print("[bold]Next steps:[/bold]")
    model_stem = Path(result.output_path).stem
    console.print(f"  Serve:  [cyan]forge serve llamacpp --model {result.output_path}[/cyan]")
    console.print(
        f"  Ollama: [cyan]forge serve ollama --model {result.output_path}"
        f" --name {model_stem}[/cyan]"
    )


@convert_app.command("gguf-vision")
@handle_errors
def convert_gguf_vision(
    model: str = typer.Option(
        ...,
        "--model",
        "-m",
        help="Path to HuggingFace VLM model directory.",
    ),
    output: str | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Output directory for GGUF files (model.gguf + mmproj.gguf).",
    ),
    install_llamacpp: bool = typer.Option(
        False,
        "--install-llamacpp",
        help="Download llama.cpp binaries if not installed.",
    ),
) -> None:
    """Convert a VLM (Vision-Language Model) to GGUF format.

    Produces two files: model.gguf (language model) and mmproj.gguf
    (vision projector). Both are needed for multimodal inference
    with llama.cpp.
    """
    from forgeml.cli.console import console, error, info, success

    model_path = Path(model).resolve()
    if not model_path.exists():
        error(f"Model path does not exist: {model_path}")
        raise typer.Exit(code=6)

    if not model_path.is_dir():
        error(f"Model path is not a directory: {model_path}")
        raise typer.Exit(code=6)

    # Determine output directory
    if output is None:
        output_dir = model_path.parent / f"{model_path.name}-gguf"
    else:
        output_dir = Path(output).resolve()

    info(f"Model: {model_path}")
    info(f"Output directory: {output_dir}")
    console.print()

    from forgeml.backends.llava import LLaVABackend
    from forgeml.exceptions import BackendError

    backend = LLaVABackend()

    try:
        with console.status("[cyan]Converting VLM to GGUF...[/cyan]"):
            model_gguf, mmproj_gguf = backend.export_gguf_vision(str(model_path), str(output_dir))
    except BackendError as exc:
        error(str(exc))
        raise typer.Exit(code=6) from None
    except Exception as exc:
        error(f"GGUF vision conversion failed: {exc}")
        raise typer.Exit(code=6) from None

    console.print()
    success("GGUF vision files created:")
    info(f"  Model: {model_gguf}")
    info(f"  mmproj: {mmproj_gguf}")

    # Next steps
    console.print()
    console.print("[bold]Next steps:[/bold]")
    console.print(
        f"  Serve: [cyan]forge serve llamacpp --model {model_gguf} --mmproj {mmproj_gguf}[/cyan]"
    )


@convert_app.command("onnx")
@handle_errors
def convert_onnx(
    model: str = typer.Option(
        ...,
        "--model",
        "-m",
        help="Path to HuggingFace model directory.",
    ),
    output: str | None = typer.Option(  # noqa: UP007
        None,
        "--output",
        "-o",
        help="Output directory for the ONNX model (defaults to <model>-onnx).",
    ),
    opset_version: int = typer.Option(
        17,
        "--opset-version",
        help="ONNX opset version.",
    ),
    quantize: bool = typer.Option(
        False,
        "--quantize",
        "-q",
        help="Apply dynamic quantization after export.",
    ),
) -> None:
    """Export a HuggingFace model to ONNX format.

    Requires the optimum library: pip install forgeml[onnx]
    """
    from forgeml.cli.console import console, error, info, success
    from forgeml.exceptions import ExportError

    model_path = Path(model).resolve()
    if not model_path.exists():
        error(f"Model path does not exist: {model_path}")
        raise typer.Exit(code=9)

    if not model_path.is_dir():
        error(f"Model path is not a directory: {model_path}")
        raise typer.Exit(code=9)

    # Determine output path
    if output is None:
        output_path = model_path.parent / f"{model_path.name}-onnx"
    else:
        output_path = Path(output).resolve()

    info(f"Model: {model_path}")
    info(f"Output: {output_path}")
    info(f"Opset version: {opset_version}")
    if quantize:
        info("Quantization: dynamic (post-export)")
    console.print()

    from forgeml.export.onnx import ONNXExporter

    exporter = ONNXExporter()

    try:
        with console.status("[cyan]Exporting to ONNX...[/cyan]"):
            result_path = exporter.export(
                model_path=model_path,
                output_path=output_path,
                opset_version=opset_version,
                quantize=quantize,
            )
    except ExportError as exc:
        error(str(exc))
        raise typer.Exit(code=9) from None

    console.print()
    success(f"ONNX model exported: {result_path}")

    # Next steps
    console.print()
    console.print("[bold]Next steps:[/bold]")
    console.print(f"  Publish: [cyan]forge publish hf --model {result_path}[/cyan]")


@convert_app.command("coreml")
@handle_errors
def convert_coreml(
    model: str = typer.Option(
        ...,
        "--model",
        "-m",
        help="Path to HuggingFace model directory.",
    ),
    output: str | None = typer.Option(  # noqa: UP007
        None,
        "--output",
        "-o",
        help="Output path for CoreML model (defaults to <model>-coreml/model.mlpackage).",
    ),
    precision: str = typer.Option(
        "float16",
        "--precision",
        help="Compute precision: float32 or float16.",
    ),
) -> None:
    """Export a HuggingFace model to Apple CoreML format.

    Requires macOS and coremltools: pip install forgeml[coreml]
    """
    from forgeml.cli.console import console, error, info, success
    from forgeml.exceptions import ExportError

    model_path = Path(model).resolve()
    if not model_path.exists():
        error(f"Model path does not exist: {model_path}")
        raise typer.Exit(code=9)

    if not model_path.is_dir():
        error(f"Model path is not a directory: {model_path}")
        raise typer.Exit(code=9)

    if precision not in ("float16", "float32"):
        error(f"Invalid precision '{precision}'. Use 'float16' or 'float32'.")
        raise typer.Exit(code=9)

    # Determine output path
    if output is None:
        output_path = model_path.parent / f"{model_path.name}-coreml" / "model.mlpackage"
    else:
        output_path = Path(output).resolve()

    info(f"Model: {model_path}")
    info(f"Output: {output_path}")
    info(f"Precision: {precision}")
    console.print()

    from forgeml.export.coreml import CoreMLExporter

    exporter = CoreMLExporter()

    try:
        with console.status("[cyan]Exporting to CoreML...[/cyan]"):
            result_path = exporter.export(
                model_path=model_path,
                output_path=output_path,
                precision=precision,
            )
    except ExportError as exc:
        error(str(exc))
        raise typer.Exit(code=9) from None

    console.print()
    success(f"CoreML model exported: {result_path}")

    # Next steps
    console.print()
    console.print("[bold]Next steps:[/bold]")
    console.print(f"  Publish: [cyan]forge publish hf --model {result_path.parent}[/cyan]")


@convert_app.command("tflite")
@handle_errors
def convert_tflite(
    model: str = typer.Option(
        ...,
        "--model",
        "-m",
        help="Path to HuggingFace model directory.",
    ),
    output: str | None = typer.Option(  # noqa: UP007
        None,
        "--output",
        "-o",
        help="Output path for TFLite model (defaults to <model>-tflite/model.tflite).",
    ),
    quantize: str = typer.Option(
        "none",
        "--quantize",
        "-q",
        help="Quantization mode: none, float16, or int8.",
    ),
    delegate: str = typer.Option(
        "cpu",
        "--delegate",
        help="Target delegate: cpu, gpu, or npu.",
    ),
) -> None:
    """Export a HuggingFace model to TensorFlow Lite format.

    Requires onnx2tf and tensorflow: pip install forgeml[tflite]
    """
    from forgeml.cli.console import console, error, info, success
    from forgeml.exceptions import ExportError

    model_path = Path(model).resolve()
    if not model_path.exists():
        error(f"Model path does not exist: {model_path}")
        raise typer.Exit(code=9)

    if not model_path.is_dir():
        error(f"Model path is not a directory: {model_path}")
        raise typer.Exit(code=9)

    # Determine output path
    if output is None:
        output_path = model_path.parent / f"{model_path.name}-tflite" / "model.tflite"
    else:
        output_path = Path(output).resolve()

    info(f"Model: {model_path}")
    info(f"Output: {output_path}")
    info(f"Quantization: {quantize}")
    info(f"Delegate: {delegate}")
    console.print()

    from forgeml.export.tflite import TFLiteExporter

    exporter = TFLiteExporter()

    try:
        with console.status("[cyan]Exporting to TFLite...[/cyan]"):
            result_path = exporter.export(
                model_path=model_path,
                output_path=output_path,
                quantize=quantize,
                delegate=delegate,
            )
    except ExportError as exc:
        error(str(exc))
        raise typer.Exit(code=9) from None

    console.print()
    success(f"TFLite model exported: {result_path}")

    # Next steps
    console.print()
    console.print("[bold]Next steps:[/bold]")
    console.print(f"  Publish: [cyan]forge publish hf --model {result_path.parent}[/cyan]")


@convert_app.command("merge-lora")
@handle_errors
def convert_merge_lora(
    adapter: str = typer.Option(
        ...,
        "--adapter",
        "-a",
        help="Path to LoRA adapter directory.",
    ),
    output: str | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Output path for merged model.",
    ),
    dtype: str = typer.Option(
        "float16",
        "--dtype",
        help="Torch dtype for loading (float16, bfloat16, float32).",
    ),
) -> None:
    """Merge a LoRA adapter with its base model.

    Loads the adapter, resolves the base model automatically, merges
    weights, and saves a full standalone model ready for GGUF conversion.
    """
    from forgeml.cli.console import console, error, info, success

    adapter_path = Path(adapter).resolve()
    if not adapter_path.exists():
        error(f"Adapter path does not exist: {adapter_path}")
        raise typer.Exit(code=6)

    if not adapter_path.is_dir():
        error(f"Adapter path is not a directory: {adapter_path}")
        raise typer.Exit(code=6)

    adapter_config = adapter_path / "adapter_config.json"
    if not adapter_config.exists():
        error(
            f"No adapter_config.json found in {adapter_path}. "
            "This does not appear to be a LoRA adapter directory."
        )
        raise typer.Exit(code=6)

    from forgeml.utils.lora_merge import merge_lora_adapter, read_adapter_base_model

    base = read_adapter_base_model(adapter_path)
    if base:
        info(f"Base model: {base}")

    if output is not None:
        output_path = Path(output).resolve()
    else:
        output_path = adapter_path.parent / f"{adapter_path.name}_merged"

    info(f"Adapter: {adapter_path}")
    info(f"Output: {output_path}")
    info(f"Dtype: {dtype}")
    console.print()

    with console.status("[cyan]Merging LoRA adapter...[/cyan]"):
        try:
            merge_lora_adapter(
                adapter_path=adapter_path,
                output_path=output_path,
                torch_dtype=dtype,
            )
        except Exception as exc:
            error(f"Merge failed: {exc}")
            raise typer.Exit(code=6) from None

    console.print()
    success(f"Merged model saved: {output_path}")

    # Next steps
    console.print()
    console.print("[bold]Next steps:[/bold]")
    console.print(f"  Convert to GGUF: [cyan]forge convert gguf --model {output_path}[/cyan]")
    console.print(
        f"  Quantize:        [cyan]forge convert gguf --model {output_path} --type q8_0[/cyan]"
    )
