"""Ollama integration — Modelfile generation and model creation."""

from __future__ import annotations

import shutil
from pathlib import Path

from forgeml.exceptions import LlamaCppError
from forgeml.utils.subprocess import safe_run

# Known chat templates for common model families
_TEMPLATES: dict[str, str] = {
    "chatml": (
        "<|im_start|>system\n{{ .System }}<|im_end|>\n"
        "<|im_start|>user\n{{ .Prompt }}<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),
    "llama": ("[INST] <<SYS>>\n{{ .System }}\n<</SYS>>\n\n{{ .Prompt }} [/INST]\n"),
    "mistral": ("[INST] {{ if .System }}{{ .System }} {{ end }}{{ .Prompt }} [/INST]"),
    "llama3": (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        "{{ .System }}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
        "{{ .Prompt }}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    ),
}


def _is_hf_model_dir(path: Path) -> bool:
    """Check if a directory looks like a HuggingFace model directory.

    Checks for config.json plus at least one safetensors or bin weights file.
    """
    if not path.is_dir():
        return False
    config = path / "config.json"
    if not config.exists():
        return False
    has_weights = any(path.glob("*.safetensors")) or any(path.glob("*.bin"))
    return has_weights


def _is_lora_adapter_dir(path: Path) -> bool:
    """Check if a directory looks like a LoRA/PEFT adapter directory.

    Checks for the presence of adapter_config.json.
    """
    if not path.is_dir():
        return False
    return (path / "adapter_config.json").exists()


def check_ollama_installed() -> bool:
    """Check if the Ollama binary is available on PATH.

    Returns:
        True if ollama is found, False otherwise.
    """
    return shutil.which("ollama") is not None


def _match_template_name(name: str) -> str | None:
    """Match a model name string against known template patterns.

    Args:
        name: Model name to match (e.g., "llama-3-8b", "mistral-7b").

    Returns:
        A template key string or None if no match.
    """
    name_lower = name.lower()

    if "llama-3" in name_lower or "llama3" in name_lower:
        return "llama3"
    if "llama" in name_lower:
        return "llama"
    if "mistral" in name_lower or "mixtral" in name_lower:
        return "mistral"
    if "qwen" in name_lower or "yi" in name_lower:
        return "chatml"

    return None


# Architecture name → template mapping for config.json fallback
_ARCH_TEMPLATES: dict[str, str] = {
    "LlamaForCausalLM": "llama",
    "MistralForCausalLM": "mistral",
    "MixtralForCausalLM": "mistral",
    "Qwen2ForCausalLM": "chatml",
}


def detect_template(model_name_or_path: str | Path) -> str | None:
    """Auto-detect a chat template based on model name or directory.

    When given a path to a directory containing config.json, reads the
    ``_name_or_path`` and ``architectures`` fields to improve detection
    accuracy (e.g. a trained model whose output dir is named "final").

    Args:
        model_name_or_path: Model name string, or path to a model directory.

    Returns:
        A template key string ("chatml", "llama", etc.) or None if unknown.
    """
    import json as _json

    path = Path(model_name_or_path)

    # If it's a directory with config.json, try to read model metadata;
    # for files (e.g. .gguf), also check the parent directory for config.json
    if path.is_dir():
        config_file = path / "config.json"
    elif path.is_file():
        config_file = path.parent / "config.json"
    else:
        config_file = None
    if config_file and config_file.exists():
        try:
            data = _json.loads(config_file.read_text(encoding="utf-8"))

            # Try _name_or_path first (original model name from training)
            name_or_path = data.get("_name_or_path", "")
            if name_or_path:
                result = _match_template_name(name_or_path)
                if result:
                    return result

            # Fall back to architectures field
            architectures = data.get("architectures", [])
            for arch in architectures:
                template = _ARCH_TEMPLATES.get(arch)
                if template:
                    return template
        except (OSError, _json.JSONDecodeError, KeyError):
            pass

    # Fall back to name-based matching (string input or dir name)
    return _match_template_name(str(path.stem) if path.suffix or path.is_dir() else str(path))


def generate_modelfile(
    gguf_path: str | Path,
    *,
    template: str | None = None,
    parameters: dict[str, float] | None = None,
    system_prompt: str | None = None,
) -> str:
    """Generate Ollama Modelfile content.

    Args:
        gguf_path: Path to the GGUF model file.
        template: Chat template key (e.g., "chatml", "llama") or raw template string.
            If None, no TEMPLATE directive is added.
        parameters: Model parameters (temperature, top_p, etc.).
        system_prompt: Default system prompt for the model.

    Returns:
        The complete Modelfile content as a string.
    """
    lines: list[str] = []

    # FROM directive — always required
    lines.append(f"FROM {Path(gguf_path).resolve()}")

    # TEMPLATE directive
    if template:
        template_content = _TEMPLATES.get(template, template)
        lines.append(f'TEMPLATE """{template_content}"""')

    # SYSTEM directive
    if system_prompt:
        lines.append(f'SYSTEM """{system_prompt}"""')

    # PARAMETER directives
    if parameters:
        for key, value in parameters.items():
            lines.append(f"PARAMETER {key} {value}")

    return "\n".join(lines) + "\n"


def create_ollama_model(
    name: str,
    gguf_path: str | Path,
    *,
    template: str | None = None,
    parameters: dict[str, float] | None = None,
    system_prompt: str | None = None,
) -> str:
    """Create an Ollama model from a GGUF file.

    Generates a Modelfile and runs `ollama create` to register the model.

    Args:
        name: Name to assign to the Ollama model.
        gguf_path: Path to the GGUF model file.
        template: Chat template key or raw template string.
        parameters: Model parameters.
        system_prompt: Default system prompt.

    Returns:
        The output from `ollama create`.

    Raises:
        LlamaCppError: If Ollama is not installed, the GGUF file doesn't exist,
            or the create command fails.
    """
    if not check_ollama_installed():
        raise LlamaCppError(
            "Ollama is not installed or not on PATH. Install it from https://ollama.com"
        )

    gguf = Path(gguf_path)
    if not gguf.exists():
        raise LlamaCppError(f"GGUF file not found: {gguf}")

    if gguf.is_dir():
        if _is_lora_adapter_dir(gguf):
            raise LlamaCppError(
                f"'{gguf}' is a LoRA adapter directory, not a GGUF file. "
                "Merge the adapter first, then convert to GGUF:\n"
                "  forge convert gguf --model <merged_model_dir>"
            )
        if _is_hf_model_dir(gguf):
            raise LlamaCppError(
                f"'{gguf}' is a HuggingFace model directory, not a GGUF file. "
                "Convert it first:\n"
                "  forge convert gguf --model " + str(gguf)
            )
        raise LlamaCppError(
            f"'{gguf}' is a directory, not a GGUF file. "
            "Provide a .gguf file or convert your model:\n"
            "  forge convert gguf --model <model_dir>"
        )

    if gguf.suffix.lower() != ".gguf":
        raise LlamaCppError(
            f"'{gguf}' is not a GGUF file (expected .gguf extension). "
            "Convert your model first:\n"
            "  forge convert gguf --model <model_dir>"
        )

    modelfile_content = generate_modelfile(
        gguf,
        template=template,
        parameters=parameters,
        system_prompt=system_prompt,
    )

    # Write Modelfile to a temp location next to the GGUF
    modelfile_path = gguf.parent / f"Modelfile.{name}"
    try:
        modelfile_path.write_text(modelfile_content, encoding="utf-8")

        result = safe_run(
            ["ollama", "create", name, "-f", str(modelfile_path)],
        )
        return result.stdout.strip() if result.stdout else ""
    except Exception:
        raise
    finally:
        # Clean up Modelfile
        if modelfile_path.exists():
            modelfile_path.unlink()
