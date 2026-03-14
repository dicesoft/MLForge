"""Hardware recommendation matrix — maps VRAM to model/batch/quant recommendations."""

from __future__ import annotations

from dataclasses import dataclass

from forgeml.hardware.types import HardwareInfo


@dataclass(frozen=True)
class Recommendation:
    """A hardware-aware training recommendation."""

    max_model_params: str
    suggested_models: list[str]
    max_batch_size: int
    quant_level: str
    max_seq_length: int
    notes: str


# VRAM tiers: (min_vram_mb, max_vram_mb, task_type) -> Recommendation
_RECOMMENDATION_TABLE: list[tuple[int, int, str, Recommendation]] = [
    # --- SFT recommendations ---
    (
        0,
        6_000,
        "sft",
        Recommendation(
            max_model_params="1B",
            suggested_models=["TinyLlama/TinyLlama-1.1B-Chat-v1.0"],
            max_batch_size=1,
            quant_level="4bit",
            max_seq_length=512,
            notes="Very limited VRAM. Use 4-bit QLoRA with small models only.",
        ),
    ),
    (
        6_000,
        8_000,
        "sft",
        Recommendation(
            max_model_params="3B",
            suggested_models=["unsloth/Llama-3.2-3B", "microsoft/phi-3-mini-4k-instruct"],
            max_batch_size=2,
            quant_level="4bit",
            max_seq_length=1024,
            notes="8GB GPUs (RTX 3060/4060). QLoRA recommended.",
        ),
    ),
    (
        8_000,
        12_000,
        "sft",
        Recommendation(
            max_model_params="7B",
            suggested_models=["unsloth/Llama-3.1-8B", "mistralai/Mistral-7B-v0.3"],
            max_batch_size=2,
            quant_level="4bit",
            max_seq_length=2048,
            notes="12GB GPUs (RTX 3060 12GB/4070). Standard QLoRA setup.",
        ),
    ),
    (
        12_000,
        24_000,
        "sft",
        Recommendation(
            max_model_params="13B",
            suggested_models=["unsloth/Llama-3.1-8B", "Qwen/Qwen2.5-14B"],
            max_batch_size=4,
            quant_level="4bit",
            max_seq_length=4096,
            notes="24GB GPUs (RTX 3090/4090). Comfortable for 7-13B models.",
        ),
    ),
    (
        24_000,
        48_000,
        "sft",
        Recommendation(
            max_model_params="34B",
            suggested_models=["codellama/CodeLlama-34b-hf", "Qwen/Qwen2.5-32B"],
            max_batch_size=4,
            quant_level="4bit",
            max_seq_length=4096,
            notes="48GB GPUs (A6000/RTX 6000 Ada). Can handle larger models.",
        ),
    ),
    (
        48_000,
        999_999,
        "sft",
        Recommendation(
            max_model_params="70B+",
            suggested_models=["meta-llama/Llama-3.1-70B", "Qwen/Qwen2.5-72B"],
            max_batch_size=8,
            quant_level="4bit",
            max_seq_length=8192,
            notes="80GB+ GPUs (A100/H100). Full-scale training possible.",
        ),
    ),
    # --- DPO recommendations (higher VRAM needs) ---
    (
        0,
        8_000,
        "dpo",
        Recommendation(
            max_model_params="1B",
            suggested_models=["TinyLlama/TinyLlama-1.1B-Chat-v1.0"],
            max_batch_size=1,
            quant_level="4bit",
            max_seq_length=512,
            notes="DPO requires reference model. Very limited at this VRAM level.",
        ),
    ),
    (
        8_000,
        12_000,
        "dpo",
        Recommendation(
            max_model_params="3B",
            suggested_models=["unsloth/Llama-3.2-3B"],
            max_batch_size=1,
            quant_level="4bit",
            max_seq_length=1024,
            notes="DPO with 3B models is tight on 12GB. Use small batch size.",
        ),
    ),
    (
        12_000,
        24_000,
        "dpo",
        Recommendation(
            max_model_params="7B",
            suggested_models=["unsloth/Llama-3.1-8B", "mistralai/Mistral-7B-v0.3"],
            max_batch_size=2,
            quant_level="4bit",
            max_seq_length=2048,
            notes="24GB GPUs work well for 7B DPO with QLoRA.",
        ),
    ),
    (
        24_000,
        48_000,
        "dpo",
        Recommendation(
            max_model_params="13B",
            suggested_models=["Qwen/Qwen2.5-14B"],
            max_batch_size=2,
            quant_level="4bit",
            max_seq_length=4096,
            notes="48GB enables comfortable 13B DPO training.",
        ),
    ),
    (
        48_000,
        999_999,
        "dpo",
        Recommendation(
            max_model_params="34B+",
            suggested_models=["codellama/CodeLlama-34b-hf", "Qwen/Qwen2.5-32B"],
            max_batch_size=4,
            quant_level="4bit",
            max_seq_length=4096,
            notes="80GB+ GPUs. Large-scale DPO training possible.",
        ),
    ),
]

# CPU-only fallback
_CPU_RECOMMENDATION = Recommendation(
    max_model_params="1B",
    suggested_models=["TinyLlama/TinyLlama-1.1B-Chat-v1.0"],
    max_batch_size=1,
    quant_level="none",
    max_seq_length=512,
    notes="No GPU detected. CPU-only training with TRL backend (very slow).",
)


def get_recommendations(
    hardware: HardwareInfo,
    task_type: str = "sft",
) -> Recommendation:
    """Get training recommendations based on detected hardware.

    Args:
        hardware: Detected hardware information.
        task_type: Training task type — "sft" or "dpo".

    Returns:
        A Recommendation for the given hardware and task.
    """
    if not hardware.has_gpu:
        return _CPU_RECOMMENDATION

    vram = hardware.total_vram_mb
    # Normalize task type
    normalized = task_type.lower().strip()
    if normalized not in ("sft", "dpo"):
        normalized = "sft"

    for min_vram, max_vram, task, rec in _RECOMMENDATION_TABLE:
        if min_vram <= vram < max_vram and task == normalized:
            return rec

    # Should not happen, but fallback to largest SFT tier
    return _RECOMMENDATION_TABLE[-1][3]
