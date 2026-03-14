"""forge predict llm — LLM text generation inference."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from forgeml.cli._error_handler import handle_errors
from forgeml.cli._predict_utils import (
    PredictionKind,
    resolve_model_path,
    save_to_file,
)
from forgeml.cli.console import console, error, info


@handle_errors
def predict_llm(
    prompt: str = typer.Option(
        ...,
        "--prompt",
        "-p",
        help="Text prompt for generation.",
    ),
    model: str | None = typer.Option(  # noqa: UP007
        None,
        "--model",
        "-m",
        help="Path to trained model directory (HF or LoRA adapter).",
    ),
    config: str | None = typer.Option(  # noqa: UP007
        None,
        "--config",
        "-c",
        help="Path to forge config YAML to auto-detect model from output.dir.",
    ),
    max_tokens: int = typer.Option(
        256,
        "--max-tokens",
        help="Maximum number of tokens to generate.",
    ),
    temperature: float = typer.Option(
        0.7,
        "--temperature",
        "-t",
        help="Sampling temperature (0.0 = greedy).",
    ),
    output_format: str = typer.Option(
        "text",
        "--format",
        "-f",
        help="Output format: text or json.",
    ),
    output: str | None = typer.Option(  # noqa: UP007
        None,
        "--output",
        "-o",
        help="Save predictions to file (supported: .json, .jsonl, .csv, .txt).",
    ),
) -> None:
    """Run LLM text generation inference.

    Loads a trained HuggingFace model or LoRA adapter and generates text
    from the given prompt. For GGUF models, use ``forge chat`` instead.
    """
    # Resolve model path
    model_path_str = resolve_model_path(model, config)
    if model_path_str is None:
        error(
            "No model path specified. Use --model <path> or --config <forge.yaml> "
            "to auto-detect from output directory."
        )
        raise typer.Exit(code=1)

    model_path = Path(model_path_str)
    if not model_path.exists():
        error(f"Model path does not exist: {model_path}")
        raise typer.Exit(code=1)

    # Reject GGUF files — they need forge chat / llama.cpp
    if model_path.is_file() and model_path.suffix.lower() == ".gguf":
        error(
            "GGUF files cannot be loaded with transformers.\n"
            "Use forge chat instead:\n"
            f"  forge chat --model {model_path}"
        )
        raise typer.Exit(code=1)

    # Lazy imports
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        error(f"Missing required package: {exc}. Install with: pip install torch transformers")
        raise typer.Exit(code=1) from None

    # Detect if this is a LoRA adapter directory
    is_lora = (model_path / "adapter_config.json").exists()

    from forgeml.utils.progress import rich_model_loading

    with rich_model_loading("Loading model"):
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_path)

            if is_lora:
                from peft import AutoPeftModelForCausalLM

                model_obj = AutoPeftModelForCausalLM.from_pretrained(
                    model_path,
                    dtype=torch.float16,
                    device_map="auto",
                )
                info("Loaded LoRA adapter model.")
            else:
                model_obj = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    dtype=torch.float16,
                    device_map="auto",
                )
            model_obj.eval()
        except ImportError as exc:
            error(f"Missing required package: {exc}.\nFor LoRA models, install: pip install peft")
            raise typer.Exit(code=1) from None
        except Exception as exc:
            error(f"Failed to load model: {exc}")
            raise typer.Exit(code=1) from None

    info(f"Model loaded: {model_path}")
    console.print()

    # Generate
    with console.status("[bold cyan]Generating..."):
        try:
            inputs = tokenizer(prompt, return_tensors="pt").to(model_obj.device)
            with torch.no_grad():
                outputs = model_obj.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature if temperature > 0 else None,
                    do_sample=temperature > 0,
                )
            # Decode only the generated tokens (exclude the prompt)
            generated_ids = outputs[0][inputs["input_ids"].shape[1] :]
            generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        except Exception as exc:
            error(f"Generation failed: {exc}")
            raise typer.Exit(code=1) from None

    # Output
    result_data = {"prompt": prompt, "generated_text": generated_text, "model": str(model_path)}
    if output_format == "json":
        console.print(json.dumps(result_data, indent=2))
    else:
        console.print(f"[bold cyan]Prompt:[/bold cyan] {prompt}")
        console.print()
        console.print(generated_text)
        console.print()

    if output:
        save_to_file(result_data, output, PredictionKind.LLM)
