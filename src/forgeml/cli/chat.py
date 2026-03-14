"""forge chat — interactive chat with a model."""

from __future__ import annotations

import time

import typer

from forgeml.cli.console import console, error, info, success

chat_app = typer.Typer(
    name="chat",
    help="Interactive chat with a model.",
    no_args_is_help=False,
)


@chat_app.callback(invoke_without_command=True)
def chat_main(
    model: str = typer.Option(
        ...,
        "--model",
        "-m",
        help="Path to GGUF model or Ollama model name.",
    ),
    system: str | None = typer.Option(  # noqa: UP007
        None,
        "--system",
        "-s",
        help="System prompt for the conversation.",
    ),
    backend: str | None = typer.Option(  # noqa: UP007
        None,
        "--backend",
        "-b",
        help="Backend to use: 'llamacpp' or 'ollama' (auto-detected if omitted).",
    ),
) -> None:
    """Start an interactive chat session with a model.

    Supports direct llama.cpp chat or Ollama backend. Use special commands
    during the session: /exit, /clear, /system <prompt>.
    """
    from pathlib import Path

    resolved_backend = backend

    # Auto-detect backend
    if resolved_backend is None:
        model_path = Path(model)
        if model_path.exists() and model_path.suffix == ".gguf":
            resolved_backend = "llamacpp"
        elif model_path.is_dir() and (model_path / "adapter_config.json").exists():
            error(
                f"'{model}' is a LoRA adapter directory and cannot be served directly.\n"
                "Options:\n"
                "  forge predict llm --model " + model + " --prompt '...'\n"
                "  Or merge + convert: forge convert gguf --model <merged_dir>"
            )
            raise typer.Exit(code=6)
        elif model_path.is_dir() and (model_path / "config.json").exists():
            error(
                f"'{model}' is a HuggingFace model directory.\n"
                "Convert to GGUF first for chat:\n"
                "  forge convert gguf --model " + model + "\n"
                "Or use: forge predict llm --model " + model + " --prompt '...'"
            )
            raise typer.Exit(code=6)
        else:
            resolved_backend = "ollama"
        info(f"Auto-detected backend: {resolved_backend}")

    if resolved_backend == "llamacpp":
        _chat_llamacpp(model, system_prompt=system)
    elif resolved_backend == "ollama":
        _chat_ollama(model, system_prompt=system)
    else:
        error(f"Unknown backend: {resolved_backend}. Use 'llamacpp' or 'ollama'.")
        raise typer.Exit(code=1)


def _chat_llamacpp(model: str, *, system_prompt: str | None = None) -> None:
    """Run a chat session against a local llama.cpp server.

    Starts a llama.cpp server in the background, then enters an
    interactive REPL using the server's chat completions API.
    """
    from pathlib import Path

    from forgeml.llamacpp.chat import ChatSession
    from forgeml.llamacpp.server import LlamaCppServer

    model_path = Path(model)
    if not model_path.exists():
        error(f"Model file not found: {model}")
        raise typer.Exit(code=6)

    server = LlamaCppServer()
    info("Starting llama.cpp server for chat...")

    try:
        server.start(model_path, port=8081)
        console.print("  Waiting for model to load...", style="dim")
        server.wait_until_ready(timeout=120.0)
    except Exception as exc:
        server.stop()
        error(str(exc))
        raise typer.Exit(code=6) from exc

    success("Model loaded. Type your message or /exit to quit.")
    console.print()

    session = ChatSession(server.base_url, system_prompt=system_prompt)
    _run_repl(session, cleanup=server.stop)


def _chat_ollama(model: str, *, system_prompt: str | None = None) -> None:
    """Run a chat session against an Ollama server."""
    from forgeml.llamacpp.chat import ChatSession

    base_url = "http://127.0.0.1:11434"

    # Check if Ollama is running
    try:
        import httpx

        resp = httpx.get(f"{base_url}/api/tags", timeout=3.0)
        if resp.status_code != 200:
            error("Ollama server is not responding. Start it with: ollama serve")
            raise typer.Exit(code=6)
    except Exception:
        error("Cannot connect to Ollama. Start it with: ollama serve")
        raise typer.Exit(code=6)

    success(f"Connected to Ollama. Chatting with model '{model}'.")
    info("Type your message or /exit to quit.")
    console.print()

    session = ChatSession(
        f"{base_url}",
        system_prompt=system_prompt,
        model=model,
    )
    _run_repl(session)


def _run_repl(
    session: object,
    *,
    cleanup: object | None = None,
) -> None:
    """Run the interactive chat REPL loop.

    Args:
        session: The ChatSession to use for sending messages.
        cleanup: Optional callable to invoke on exit (e.g., server.stop).
    """
    try:
        while True:
            try:
                user_input = console.input("[bold green]You>[/bold green] ")
            except EOFError:
                break

            text = user_input.strip()
            if not text:
                continue

            # Check for exit keywords
            if text.lower() in ("exit", "quit"):
                break

            # Handle special commands
            if text.startswith("/"):
                result = session.handle_command(text)
                if result is None:
                    # /exit or /quit
                    break
                info(result)
                continue

            # Send message and stream response
            console.print("[bold cyan]Assistant>[/bold cyan] ", end="")
            start_time = time.monotonic()
            try:
                response = session.send_message(text)
                elapsed = time.monotonic() - start_time
            except Exception as exc:
                console.print()
                error(str(exc))
                continue

            # Print newline after streaming and stats
            console.print()
            token_count = len(response.split())
            if elapsed > 0:
                tokens_per_sec = token_count / elapsed
                console.print(
                    f"  [dim]~{token_count} words, {elapsed:.1f}s "
                    f"({tokens_per_sec:.1f} words/sec)[/dim]"
                )
            console.print()

    except KeyboardInterrupt:
        console.print()
        info("Chat ended.")
    finally:
        if cleanup and callable(cleanup):
            cleanup()
