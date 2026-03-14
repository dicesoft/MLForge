"""Data processors — format-specific text formatting for training."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from forgeml.data.formats import DataFormat
from forgeml.exceptions import ConfigError

if TYPE_CHECKING:
    from forgeml.config.models import ForgeConfig

logger = logging.getLogger(__name__)


def _map_with_progress(dataset: Any, fn: Any, desc: str = "Processing", **map_kwargs: Any) -> Any:
    """Wrap dataset.map() with a Rich progress bar showing %, count, and ETA.

    Args:
        dataset: HuggingFace Dataset to map over.
        fn: Function to apply to each example.
        desc: Description label for the progress bar.
        **map_kwargs: Additional keyword arguments passed to dataset.map().

    Returns:
        The mapped dataset.
    """
    from rich.progress import (
        BarColumn,
        MofNCompleteColumn,
        Progress,
        SpinnerColumn,
        TextColumn,
        TimeRemainingColumn,
    )

    from forgeml.cli.console import console

    total = len(dataset)
    progress = Progress(
        SpinnerColumn(),
        TextColumn(f"[bold cyan]{desc}"),
        BarColumn(complete_style="green"),
        MofNCompleteColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeRemainingColumn(),
        console=console,
    )
    task_id = progress.add_task(desc, total=total)

    original_fn = fn

    def tracked_fn(example: Any) -> Any:
        result = original_fn(example)
        progress.advance(task_id)
        return result

    map_kwargs.pop("desc", None)  # we handle progress display ourselves

    # Suppress native tqdm bars from datasets.map() — we show our own Rich bar
    from datasets.utils import disable_progress_bars, enable_progress_bars

    disable_progress_bars()
    try:
        with progress:
            return dataset.map(tracked_fn, **map_kwargs)
    finally:
        enable_progress_bars()  # restore for any later non-forge calls


def process_dataset(dataset: Any, config: ForgeConfig) -> Any:
    """Process a dataset by applying format-specific transformations.

    Args:
        dataset: HuggingFace Dataset to process.
        config: Full ForgeML configuration.

    Returns:
        Processed dataset with a 'text' column ready for training.
    """
    fmt_str = config.dataset.format
    if fmt_str is None:
        fmt_str = "completion"

    try:
        fmt = DataFormat(fmt_str)
    except ValueError:
        raise ConfigError(f"Unknown dataset format: '{fmt_str}'")

    processor = _FORMAT_PROCESSORS.get(fmt)
    if processor is None:
        raise ConfigError(f"No processor available for format '{fmt.value}'")

    max_seq_length = config.training.max_seq_length
    processed = processor(dataset, config)

    # Truncation: if text column exists, truncate to approximate max_seq_length chars
    # (Actual token-level truncation happens in the trainer, this is a safety net)
    if "text" in processed.column_names:
        processed = _map_with_progress(
            processed,
            lambda x: {"text": x["text"][: max_seq_length * 4]},
            desc="Truncating long samples",
        )

    return processed


def _process_chatml(dataset: Any, config: ForgeConfig) -> Any:
    """Format ChatML data (messages field with role/content dicts)."""

    def format_chatml(example: dict[str, Any]) -> dict[str, str]:
        messages = example.get("messages", [])
        parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
        parts.append("<|im_start|>assistant\n")
        return {"text": "\n".join(parts)}

    return _map_with_progress(
        dataset,
        format_chatml,
        desc="Formatting ChatML",
        remove_columns=dataset.column_names,
    )


def _process_alpaca(dataset: Any, config: ForgeConfig) -> Any:
    """Format Alpaca data (instruction/input/output fields)."""

    def format_alpaca(example: dict[str, Any]) -> dict[str, str]:
        instruction = example.get("instruction", "")
        input_text = example.get("input", "")
        output = example.get("output", "")

        if input_text:
            text = (
                f"### Instruction:\n{instruction}\n\n"
                f"### Input:\n{input_text}\n\n"
                f"### Response:\n{output}"
            )
        else:
            text = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"

        return {"text": text}

    return _map_with_progress(
        dataset,
        format_alpaca,
        desc="Formatting Alpaca",
        remove_columns=dataset.column_names,
    )


def _process_sharegpt(dataset: Any, config: ForgeConfig) -> Any:
    """Format ShareGPT data (conversations field with from/value dicts)."""

    def format_sharegpt(example: dict[str, Any]) -> dict[str, str]:
        conversations = example.get("conversations", [])
        parts = []
        for turn in conversations:
            role = turn.get("from", "human")
            value = turn.get("value", "")
            if role == "human":
                parts.append(f"<|im_start|>user\n{value}<|im_end|>")
            elif role == "gpt":
                parts.append(f"<|im_start|>assistant\n{value}<|im_end|>")
            elif role == "system":
                parts.append(f"<|im_start|>system\n{value}<|im_end|>")
        return {"text": "\n".join(parts)}

    return _map_with_progress(
        dataset,
        format_sharegpt,
        desc="Formatting ShareGPT",
        remove_columns=dataset.column_names,
    )


def _process_dpo(dataset: Any, config: ForgeConfig) -> Any:
    """Format DPO data — keep prompt/chosen/rejected columns as-is for DPOTrainer."""
    required = {"prompt", "chosen", "rejected"}
    cols = set(dataset.column_names)
    if not required.issubset(cols):
        missing = required - cols
        raise ConfigError(
            f"DPO dataset missing required columns: {', '.join(sorted(missing))}. "
            f"Required: prompt, chosen, rejected."
        )
    # DPOTrainer expects these columns directly, no transformation needed
    return dataset


def _process_completion(dataset: Any, config: ForgeConfig) -> Any:
    """Format completion data — expects a 'text' column already."""
    if "text" not in dataset.column_names:
        # Try to find a suitable text column
        text_col = config.dataset.columns.get("text") if config.dataset.columns else None
        if text_col and text_col in dataset.column_names:
            dataset = dataset.rename_column(text_col, "text")
        else:
            # Use the first string column
            for col in dataset.column_names:
                dataset = dataset.rename_column(col, "text")
                break
    return dataset


def _process_code_alpaca(dataset: Any, config: ForgeConfig) -> Any:
    """Format Code Alpaca data (instruction/output/language fields)."""

    def format_code_alpaca(example: dict[str, Any]) -> dict[str, str]:
        instruction = example.get("instruction", "")
        output = example.get("output", "")
        language = example.get("language", "")

        parts = []
        if language:
            parts.append(f"### Language: {language}")
        parts.append(f"### Instruction:\n{instruction}")
        parts.append(f"### Response:\n{output}")
        return {"text": "\n".join(parts)}

    return _map_with_progress(
        dataset,
        format_code_alpaca,
        desc="Formatting Code Alpaca",
        remove_columns=dataset.column_names,
    )


def _process_kto(dataset: Any, config: ForgeConfig) -> Any:
    """Format KTO data — keep prompt/completion/label columns for KTOTrainer."""
    required = {"prompt", "completion", "label"}
    cols = set(dataset.column_names)
    if not required.issubset(cols):
        missing = required - cols
        raise ConfigError(
            f"KTO dataset missing required columns: {', '.join(sorted(missing))}. "
            f"Required: prompt, completion, label."
        )
    # KTOTrainer expects these columns directly, no transformation needed
    return dataset


def _process_triplet(dataset: Any, config: ForgeConfig) -> Any:
    """Format triplet data — keep anchor/positive/negative columns for embedding training."""
    required = {"anchor", "positive", "negative"}
    cols = set(dataset.column_names)
    if not required.issubset(cols):
        missing = required - cols
        raise ConfigError(
            f"Triplet dataset missing required columns: {', '.join(sorted(missing))}. "
            f"Required: anchor, positive, negative."
        )
    return dataset


def _process_scored_pair(dataset: Any, config: ForgeConfig) -> Any:
    """Format scored pair data — keep sentence1/sentence2/score columns."""
    required = {"sentence1", "sentence2", "score"}
    cols = set(dataset.column_names)
    if not required.issubset(cols):
        missing = required - cols
        raise ConfigError(
            f"Scored pair dataset missing required columns: {', '.join(sorted(missing))}. "
            f"Required: sentence1, sentence2, score."
        )
    return dataset


_FORMAT_PROCESSORS: dict[DataFormat, Any] = {
    DataFormat.CHATML: _process_chatml,
    DataFormat.ALPACA: _process_alpaca,
    DataFormat.SHAREGPT: _process_sharegpt,
    DataFormat.DPO_PAIRS: _process_dpo,
    DataFormat.COMPLETION: _process_completion,
    DataFormat.CODE_ALPACA: _process_code_alpaca,
    DataFormat.KTO: _process_kto,
    DataFormat.TRIPLET: _process_triplet,
    DataFormat.SCORED_PAIR: _process_scored_pair,
}
