"""forge serve — serve models via llama.cpp or Ollama."""

from __future__ import annotations

from pathlib import Path

import typer

from forgeml.cli.console import console, error, info, success, warning

serve_app = typer.Typer(
    name="serve",
    help="Serve models for inference.",
    no_args_is_help=True,
)


@serve_app.command("llamacpp")
def serve_llamacpp(
    model: str = typer.Option(
        ...,
        "--model",
        "-m",
        help="Path to GGUF model file.",
    ),
    port: int = typer.Option(
        8080,
        "--port",
        "-p",
        help="Server port.",
    ),
    ctx_size: int = typer.Option(
        2048,
        "--ctx-size",
        help="Context window size.",
    ),
    gpu_layers: int = typer.Option(
        -1,
        "--gpu-layers",
        "-ngl",
        help="Number of layers to offload to GPU (-1 for all).",
    ),
) -> None:
    """Start a llama.cpp inference server.

    Serves a GGUF model via the llama-server binary with an OpenAI-compatible API.
    The server runs until interrupted with Ctrl+C.
    """
    from forgeml.llamacpp.server import LlamaCppServer

    model_path = Path(model)
    if not model_path.exists():
        error(f"Model file not found: {model}")
        raise typer.Exit(code=6)

    # Validate model path type (matching serve_ollama validation)
    from forgeml.llamacpp.ollama import _is_hf_model_dir, _is_lora_adapter_dir

    if model_path.is_dir():
        if _is_lora_adapter_dir(model_path):
            error(
                f"'{model_path}' is a LoRA adapter directory.\n"
                "Merge the adapter with the base model first, then convert to GGUF:\n"
                "  forge convert gguf --model <merged_model_dir>"
            )
            raise typer.Exit(code=6)
        if _is_hf_model_dir(model_path):
            error(
                f"'{model_path}' is a HuggingFace model directory, not a GGUF file.\n"
                "Convert it first: forge convert gguf --model " + str(model_path)
            )
            raise typer.Exit(code=6)
        error(
            f"'{model_path}' is a directory, not a GGUF file.\n"
            "Provide a .gguf file or convert your model: forge convert gguf --model <model_dir>"
        )
        raise typer.Exit(code=6)

    if model_path.is_file() and model_path.suffix.lower() != ".gguf":
        warning(
            f"'{model_path}' is not a GGUF file (expected .gguf extension).\n"
            "Convert your model first: forge convert gguf --model <model_dir>"
        )
        raise typer.Exit(code=6)

    server = LlamaCppServer()

    # Try to use managed llama.cpp binary
    binary: str | None = None
    try:
        from forgeml.llamacpp.manager import LlamaCppManager

        mgr = LlamaCppManager()
        binary_path = mgr.get_binary_path("llama-server")
        if binary_path.exists():
            binary = str(binary_path)
    except Exception:
        pass

    try:
        info(f"Starting llama.cpp server on port {port}...")
        server.start(model_path, port=port, ctx_size=ctx_size, gpu_layers=gpu_layers, binary=binary)
    except Exception as exc:
        msg = str(exc)
        if "not found" in msg.lower():
            msg += "\n  Tip: forge convert gguf --install-llamacpp"
        error(msg)
        raise typer.Exit(code=6) from exc

    # Wait for server to be ready
    try:
        console.print("  Waiting for server to be ready...", style="dim")
        server.wait_until_ready(timeout=60.0)
    except Exception as exc:
        server.stop()
        error(str(exc))
        raise typer.Exit(code=6) from exc

    success(f"Server is ready at {server.base_url}")
    console.print()
    console.print("[bold]Server info:[/bold]")
    console.print(f"  Model:    {model_path.name}")
    console.print(f"  URL:      {server.base_url}")
    console.print(f"  Health:   {server.base_url}/health")
    console.print(f"  API:      {server.base_url}/v1/chat/completions")
    console.print()
    console.print("[bold]Next steps:[/bold]")
    console.print(f"  curl {server.base_url}/v1/chat/completions \\")
    console.print('    -H "Content-Type: application/json" \\')
    console.print('    -d \'{"messages": [{"role": "user", "content": "Hello!"}]}\'')
    console.print()
    console.print(f"  Or use: forge chat --model {model} --backend llamacpp")
    console.print()
    info("Press Ctrl+C to stop the server.")

    # Keep running until Ctrl+C
    try:
        while server.is_running:
            import time

            time.sleep(1.0)
    except KeyboardInterrupt:
        console.print()
        info("Shutting down server...")
    finally:
        server.stop()
        success("Server stopped.")


@serve_app.command("ollama")
def serve_ollama(
    model: str = typer.Option(
        ...,
        "--model",
        "-m",
        help="Path to GGUF model file.",
    ),
    name: str = typer.Option(
        ...,
        "--name",
        "-n",
        help="Name for the Ollama model.",
    ),
    template: str | None = typer.Option(  # noqa: UP007
        None,
        "--template",
        "-t",
        help="Chat template override (chatml, llama, llama3, mistral, or raw template).",
    ),
) -> None:
    """Create an Ollama model from a GGUF file.

    Generates a Modelfile and registers the model with Ollama.
    """
    from forgeml.llamacpp.ollama import (
        _is_hf_model_dir,
        _is_lora_adapter_dir,
        check_ollama_installed,
        create_ollama_model,
        detect_template,
    )

    model_path = Path(model)
    if not model_path.exists():
        error(f"Model file not found: {model}")
        raise typer.Exit(code=6)

    # Validate model path
    if model_path.is_file() and model_path.suffix.lower() != ".gguf":
        error(
            f"'{model_path}' is not a GGUF file (expected .gguf extension).\n"
            "Convert your model first: forge convert gguf --model <model_dir>"
        )
        raise typer.Exit(code=6)

    if model_path.is_dir():
        if _is_lora_adapter_dir(model_path):
            error(
                f"'{model_path}' is a LoRA adapter directory.\n"
                "Merge the adapter with the base model first, then convert to GGUF:\n"
                "  forge convert gguf --model <merged_model_dir>"
            )
            raise typer.Exit(code=6)
        if _is_hf_model_dir(model_path):
            warning(
                f"'{model_path}' is a HuggingFace model directory, not a GGUF file.\n"
                "Convert it first: forge convert gguf --model " + str(model_path)
            )
            raise typer.Exit(code=6)
        error(
            f"'{model_path}' is a directory, not a GGUF file.\n"
            "Provide a .gguf file or convert your model: forge convert gguf --model <model_dir>"
        )
        raise typer.Exit(code=6)

    if not check_ollama_installed():
        error("Ollama is not installed or not on PATH.")
        info("Install Ollama from: https://ollama.com")
        raise typer.Exit(code=6)

    # Auto-detect template if not provided
    effective_template = template
    if effective_template is None:
        detected = detect_template(model_path)
        if detected:
            effective_template = detected
            info(f"Auto-detected template: {detected}")
        else:
            warning(
                "Could not auto-detect chat template. Model may need --template flag.\n"
                "  Available templates: chatml, llama, llama3, mistral"
            )

    info(f"Creating Ollama model '{name}' from {model_path.name}...")

    try:
        output = create_ollama_model(
            name,
            model_path,
            template=effective_template,
        )
        if output:
            console.print(f"  {output}", style="dim")
    except Exception as exc:
        error(str(exc))
        raise typer.Exit(code=6) from exc

    console.print()
    success(f"Ollama model '{name}' created successfully!")
    console.print()
    console.print("[bold]Next steps:[/bold]")
    console.print(f"  Run with Ollama:    ollama run {name}")
    console.print(f"  Chat with ForgeML:  forge chat --model {name} --backend ollama")
    console.print("  List models:        ollama list")


@serve_app.command("vllm")
def serve_vllm(
    model: str = typer.Option(
        ...,
        "--model",
        "-m",
        help="Path to HuggingFace model directory or model name.",
    ),
    port: int = typer.Option(
        8000,
        "--port",
        "-p",
        help="Server port.",
    ),
    tensor_parallel: int = typer.Option(
        1,
        "--tensor-parallel",
        "--tp",
        help="Number of tensor parallel GPUs.",
    ),
    gpu_memory_utilization: float = typer.Option(
        0.9,
        "--gpu-memory-utilization",
        help="Fraction of GPU memory to use (0.0-1.0).",
    ),
    max_model_len: int | None = typer.Option(  # noqa: UP007
        None,
        "--max-model-len",
        help="Maximum model context length (auto-detected if not set).",
    ),
) -> None:
    """Start a vLLM inference server with OpenAI-compatible API.

    Provides high-throughput serving with PagedAttention, continuous batching,
    and tensor parallelism. Linux only.
    """
    from forgeml.exceptions import ServingError
    from forgeml.serving.vllm_server import VLLMServer

    model_path = Path(model)
    if model_path.exists() and not model_path.is_dir():
        error(f"Model path is not a directory: {model}")
        raise typer.Exit(code=14)

    server = VLLMServer()

    try:
        info(f"Starting vLLM server on port {port}...")
        server.start(
            model_path,
            port=port,
            tensor_parallel=tensor_parallel,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
        )
    except ServingError as exc:
        error(str(exc))
        raise typer.Exit(code=14) from None

    # Wait for server to be ready
    try:
        console.print("  Waiting for server to be ready...", style="dim")
        server.wait_until_ready(timeout=120.0)
    except ServingError as exc:
        server.stop()
        error(str(exc))
        raise typer.Exit(code=14) from None

    success(f"vLLM server is ready at {server.base_url}")
    console.print()
    console.print("[bold]Server info:[/bold]")
    console.print(f"  Model:    {model}")
    console.print(f"  URL:      {server.base_url}")
    console.print(f"  Health:   {server.base_url}/health")
    console.print(f"  API:      {server.base_url}/v1/chat/completions")
    console.print(f"  TP:       {tensor_parallel}")
    console.print()
    console.print("[bold]Next steps:[/bold]")
    console.print(f"  curl {server.base_url}/v1/chat/completions \\")
    console.print('    -H "Content-Type: application/json" \\')
    console.print(
        '    -d \'{"model": "' + model + '", "messages": [{"role": "user", "content": "Hello!"}]}\''
    )
    console.print()
    info("Press Ctrl+C to stop the server.")

    # Keep running until Ctrl+C
    try:
        while server.is_running:
            import time

            time.sleep(1.0)
    except KeyboardInterrupt:
        console.print()
        info("Shutting down vLLM server...")
    finally:
        server.stop()
        success("vLLM server stopped.")


@serve_app.command("gradio")
def serve_gradio(
    model: str = typer.Option(
        ...,
        "--model",
        "-m",
        help="Path to model directory.",
    ),
    task: str = typer.Option(
        "auto",
        "--task",
        "-t",
        help="Task type (e.g. text/chat, vision/classification) or 'auto' to detect.",
    ),
    port: int = typer.Option(
        7860,
        "--port",
        "-p",
        help="Server port.",
    ),
    share: bool = typer.Option(
        False,
        "--share",
        help="Create a public Gradio share link.",
    ),
) -> None:
    """Launch a Gradio demo UI for a trained model.

    Auto-detects the task type from model metadata and generates an
    appropriate interactive interface. Requires gradio: pip install forgeml[gradio]
    """
    from forgeml.exceptions import ServingError
    from forgeml.serving.gradio_demo import detect_task_type, launch_gradio_demo

    model_path = Path(model).resolve()
    if not model_path.exists():
        error(f"Model path does not exist: {model_path}")
        raise typer.Exit(code=14)

    if not model_path.is_dir():
        error(f"Model path is not a directory: {model_path}")
        raise typer.Exit(code=14)

    # Show detected task type
    effective_task = task
    if effective_task == "auto":
        detected = detect_task_type(model_path)
        if detected:
            info(f"Auto-detected task type: {detected}")
            effective_task = detected
        else:
            warning("Could not auto-detect task type. Specify with --task (e.g. --task text/chat).")
            raise typer.Exit(code=14)

    info(f"Model: {model_path}")
    info(f"Task: {effective_task}")
    info(f"Port: {port}")
    if share:
        info("Share: public link will be generated")
    console.print()

    try:
        info(f"Starting Gradio demo on port {port}...")
        launch_gradio_demo(
            model_path=model_path,
            task_type=effective_task,
            port=port,
            share=share,
        )
    except ServingError as exc:
        error(str(exc))
        raise typer.Exit(code=14) from None
