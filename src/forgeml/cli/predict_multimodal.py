"""forge predict multimodal — VLM inference."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from forgeml.cli._error_handler import handle_errors
from forgeml.cli._predict_utils import (
    _IMAGE_EXTENSIONS,
    PredictionKind,
    resolve_model_path,
    save_to_file,
    suppress_tqdm,
)
from forgeml.cli.console import console, error, info, success


@handle_errors
def predict_multimodal(
    image_path: str = typer.Argument(
        ...,
        help="Path to an image file.",
    ),
    prompt: str = typer.Option(
        ...,
        "--prompt",
        "-p",
        help="Text question/prompt about the image.",
    ),
    model: str | None = typer.Option(  # noqa: UP007
        None,
        "--model",
        "-m",
        help="Path to trained VLM model directory.",
    ),
    config: str | None = typer.Option(  # noqa: UP007
        None,
        "--config",
        "-c",
        help="Path to forge config YAML to auto-detect model from output.dir.",
    ),
    max_tokens: int = typer.Option(
        200,
        "--max-tokens",
        help="Maximum tokens to generate.",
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
    """Run multimodal VLM inference on an image with a text prompt.

    Loads a LLaVA or similar vision-language model and generates a text
    response to the given image + prompt pair.
    """
    img_p = Path(image_path)
    if not img_p.exists():
        error(f"Image path does not exist: {image_path}")
        raise typer.Exit(code=1)

    if img_p.suffix.lower() not in _IMAGE_EXTENSIONS:
        error(
            f"Unsupported image format: {img_p.suffix}\n"
            f"Supported: {', '.join(sorted(_IMAGE_EXTENSIONS))}"
        )
        raise typer.Exit(code=1)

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

    # Lazy imports
    try:
        import torch
        from transformers import AutoProcessor
    except ImportError as exc:
        error(f"Missing required package: {exc}. Install with: pip install torch transformers")
        raise typer.Exit(code=1) from None

    try:
        from PIL import Image
    except ImportError:
        error("Pillow is required for image processing. Install with: pip install Pillow")
        raise typer.Exit(code=1) from None

    # Detect LoRA adapter
    is_lora = (model_path / "adapter_config.json").exists()

    with console.status("[bold cyan]Loading VLM model..."), suppress_tqdm():
        try:
            processor = AutoProcessor.from_pretrained(model_path)

            if is_lora:
                from peft import AutoPeftModelForCausalLM

                model_obj = AutoPeftModelForCausalLM.from_pretrained(
                    model_path,
                    torch_dtype=torch.float16,
                    device_map="auto",
                )
                info("Loaded LoRA adapter VLM.")
            else:
                from transformers import LlavaForConditionalGeneration

                model_obj = LlavaForConditionalGeneration.from_pretrained(
                    model_path,
                    torch_dtype=torch.float16,
                    device_map="auto",
                )
            model_obj.eval()
        except ImportError as exc:
            error(
                f"Missing required package: {exc}.\n"
                "For LoRA models: pip install peft\n"
                "For LLaVA: pip install transformers"
            )
            raise typer.Exit(code=1) from None
        except Exception as exc:
            error(f"Failed to load VLM model: {exc}")
            raise typer.Exit(code=1) from None

    info(f"Model loaded: {model_path}")
    console.print()

    # Load image and generate
    with console.status("[bold cyan]Generating response..."):
        try:
            image = Image.open(img_p).convert("RGB")
            prompt_text = f"USER: <image>\n{prompt}\nASSISTANT:"

            inputs = processor(text=prompt_text, images=image, return_tensors="pt")
            # Move to model device
            device = next(model_obj.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                output_ids = model_obj.generate(**inputs, max_new_tokens=max_tokens)

            # Decode and strip prompt portion
            full_output = processor.decode(output_ids[0], skip_special_tokens=True)
            # Extract only the ASSISTANT response
            if "ASSISTANT:" in full_output:
                generated_text = full_output.split("ASSISTANT:")[-1].strip()
            else:
                # Fallback: strip input tokens
                input_len = inputs["input_ids"].shape[1]
                generated_ids = output_ids[0][input_len:]
                generated_text = processor.decode(generated_ids, skip_special_tokens=True)
        except Exception as exc:
            error(f"Generation failed: {exc}")
            raise typer.Exit(code=1) from None

    # Output
    result_data = {
        "image": str(img_p),
        "prompt": prompt,
        "generated_text": generated_text,
        "model": str(model_path),
    }
    if output_format == "json":
        console.print(json.dumps(result_data, indent=2))
    else:
        console.print(f"[bold cyan]Image:[/bold cyan] {img_p}")
        console.print(f"[bold cyan]Prompt:[/bold cyan] {prompt}")
        console.print()
        console.print(generated_text)
        console.print()

    if output:
        save_to_file(result_data, output, PredictionKind.MULTIMODAL)

    success("Generation complete.")
