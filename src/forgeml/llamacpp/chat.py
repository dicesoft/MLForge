"""llama.cpp chat wrapper — interactive CLI using llama-cli."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from forgeml.exceptions import LlamaCppError


def start_chat(
    model_path: str | Path,
    *,
    system_prompt: str | None = None,
    ctx_size: int = 2048,
    gpu_layers: int = -1,
) -> None:
    """Launch an interactive chat session using llama-cli.

    Streams token output by reading stdout line-by-line.
    Exits cleanly on Ctrl+C or when the user types "exit"/"quit".

    Args:
        model_path: Path to the GGUF model file.
        system_prompt: Optional system prompt to set context.
        ctx_size: Context window size.
        gpu_layers: Number of layers to offload to GPU (-1 for all).

    Raises:
        LlamaCppError: If the model file doesn't exist or llama-cli is not found.
    """
    model = Path(model_path)
    if not model.exists():
        raise LlamaCppError(f"Model file not found: {model}")

    cmd = [
        "llama-cli",
        "--model",
        str(model),
        "--ctx-size",
        str(ctx_size),
        "--n-gpu-layers",
        str(gpu_layers),
        "--interactive",
        "--color",
    ]

    if system_prompt:
        cmd.extend(["--prompt", system_prompt])

    try:
        process = subprocess.Popen(
            cmd,
            stdin=sys.stdin,
            stdout=sys.stdout,
            stderr=sys.stderr,
            text=True,
            shell=False,  # noqa: S603
        )
    except FileNotFoundError as exc:
        raise LlamaCppError(
            "llama-cli binary not found. Install llama.cpp or ensure llama-cli is on your PATH."
        ) from exc
    except OSError as exc:
        raise LlamaCppError(f"Failed to start llama-cli: {exc}") from exc

    try:
        process.wait()
    except KeyboardInterrupt:
        process.terminate()
        try:
            process.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


class ChatSession:
    """Interactive chat REPL with conversation history and special commands.

    Manages a conversation loop where user input is sent to a llama.cpp
    server via its /v1/chat/completions endpoint with streaming.
    """

    SPECIAL_COMMANDS = {"/exit", "/quit", "/clear", "/system"}

    def __init__(
        self,
        base_url: str,
        *,
        system_prompt: str | None = None,
        model: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.system_prompt = system_prompt
        self.model = model
        self.history: list[dict[str, str]] = []
        if system_prompt:
            self.history.append({"role": "system", "content": system_prompt})

    def clear_history(self) -> None:
        """Clear conversation history, keeping the system prompt if set."""
        self.history.clear()
        if self.system_prompt:
            self.history.append({"role": "system", "content": self.system_prompt})

    def set_system_prompt(self, prompt: str) -> None:
        """Update the system prompt and reset the conversation.

        Args:
            prompt: New system prompt text.
        """
        self.system_prompt = prompt
        self.clear_history()

    def send_message(self, user_message: str) -> str:
        """Send a message and stream the response.

        Args:
            user_message: The user's message text.

        Returns:
            The complete assistant response text.

        Raises:
            LlamaCppError: If the server request fails.
        """
        import httpx

        self.history.append({"role": "user", "content": user_message})

        payload: dict[str, object] = {
            "messages": list(self.history),
            "stream": True,
        }
        if self.model:
            payload["model"] = self.model

        full_response = ""
        try:
            with httpx.stream(
                "POST",
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                timeout=120.0,
            ) as resp:
                if resp.status_code != 200:
                    raise LlamaCppError(f"Server returned HTTP {resp.status_code}")
                for line in resp.iter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data.strip() == "[DONE]":
                        break
                    import json

                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices", [])
                    if choices:
                        delta = choices[0].get("delta", {})
                        token = delta.get("content", "")
                        if token:
                            full_response += token
                            sys.stdout.write(token)
                            sys.stdout.flush()
        except httpx.ConnectError as exc:
            raise LlamaCppError(
                f"Could not connect to server at {self.base_url}. Is the server running?"
            ) from exc
        except httpx.TimeoutException as exc:
            raise LlamaCppError("Server request timed out.") from exc

        self.history.append({"role": "assistant", "content": full_response})
        return full_response

    def handle_command(self, command: str) -> str | None:
        """Handle a special command (/exit, /clear, /system).

        Args:
            command: The command string starting with '/'.

        Returns:
            A status message, or None if the command is /exit (caller should quit).
        """
        parts = command.strip().split(maxsplit=1)
        cmd = parts[0].lower()

        if cmd in ("/exit", "/quit"):
            return None

        if cmd == "/clear":
            self.clear_history()
            return "Conversation cleared."

        if cmd == "/system":
            if len(parts) < 2:
                return f"Current system prompt: {self.system_prompt or '(none)'}"
            self.set_system_prompt(parts[1])
            return "System prompt updated."

        return f"Unknown command: {cmd}. Available: /exit, /clear, /system <prompt>"
