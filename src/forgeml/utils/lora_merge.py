"""LoRA adapter merge utilities."""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def read_adapter_base_model(adapter_path: Path) -> str | None:
    """Read the base model name from an adapter_config.json file.

    Returns the ``base_model_name_or_path`` value, or ``None`` if the
    file is missing, malformed, or the key is absent.
    """
    config_file = adapter_path / "adapter_config.json"
    if not config_file.exists():
        return None
    try:
        data = json.loads(config_file.read_text(encoding="utf-8"))
        return data.get("base_model_name_or_path")
    except Exception:
        return None


def merge_lora_adapter(
    adapter_path: Path,
    output_path: Path,
    *,
    torch_dtype: str = "float16",
    device_map: str = "auto",
) -> Path:
    """Merge a LoRA adapter with its base model and save the result.

    Uses ``AutoPeftModelForCausalLM`` to load the adapter (which
    auto-resolves the base model from HuggingFace), calls
    ``merge_and_unload()``, and saves the merged model + tokenizer.

    Returns *output_path* on success.

    Raises :class:`~forgeml.exceptions.BackendError` on failure.
    """
    from forgeml.exceptions import BackendError

    try:
        import torch
    except ImportError as exc:
        raise BackendError(
            "PyTorch is required for LoRA merging. Install with: pip install torch"
        ) from exc

    try:
        from peft import AutoPeftModelForCausalLM
    except ImportError as exc:
        raise BackendError(
            "peft is required for LoRA merging. Install with: pip install peft"
        ) from exc

    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise BackendError(
            "transformers is required for LoRA merging. "
            "Install with: pip install transformers"
        ) from exc

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    pt_dtype = dtype_map.get(torch_dtype, torch.float16)

    from forgeml.utils.progress import rich_model_loading

    try:
        with rich_model_loading("Merging LoRA adapter"):
            model = AutoPeftModelForCausalLM.from_pretrained(
                str(adapter_path),
                dtype=pt_dtype,
                device_map=device_map,
            )
            merged = model.merge_and_unload()

            output_path.mkdir(parents=True, exist_ok=True)
            merged.save_pretrained(output_path)

            tokenizer = AutoTokenizer.from_pretrained(str(adapter_path))
            tokenizer.save_pretrained(output_path)
    except BackendError:
        raise
    except RuntimeError as exc:
        msg = str(exc)
        if ("CUDA out of memory" in msg or "OutOfMemoryError" in msg) and device_map != "cpu":
            logger.warning("GPU OOM during merge — retrying on CPU...")
            import gc

            gc.collect()
            torch.cuda.empty_cache()
            try:
                with rich_model_loading("Merging LoRA adapter (CPU fallback)"):
                    model = AutoPeftModelForCausalLM.from_pretrained(
                        str(adapter_path),
                        dtype=pt_dtype,
                        device_map="cpu",
                    )
                    merged = model.merge_and_unload()

                    output_path.mkdir(parents=True, exist_ok=True)
                    merged.save_pretrained(output_path)

                    tokenizer = AutoTokenizer.from_pretrained(str(adapter_path))
                    tokenizer.save_pretrained(output_path)
            except Exception as retry_exc:
                raise BackendError(
                    f"LoRA merge failed on CPU fallback: {retry_exc}"
                ) from retry_exc
        else:
            raise BackendError(f"LoRA merge failed: {exc}") from exc
    except Exception as exc:
        raise BackendError(f"LoRA merge failed: {exc}") from exc

    return output_path
