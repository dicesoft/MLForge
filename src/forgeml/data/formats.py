"""Data format definitions and column mappings."""

from __future__ import annotations

import enum


class DataFormat(str, enum.Enum):
    """Supported data formats for training."""

    CHATML = "chatml"
    ALPACA = "alpaca"
    SHAREGPT = "sharegpt"
    DPO_PAIRS = "dpo_pairs"
    COMPLETION = "completion"
    CODE_ALPACA = "code_alpaca"
    KTO = "kto"
    TRIPLET = "triplet"
    SCORED_PAIR = "scored_pair"
    CONLL = "conll"
    ARTICLE_SUMMARY = "article_summary"
    PARALLEL_CORPUS = "parallel_corpus"
    SQUAD = "squad"


# Required columns per format
_COLUMN_MAPPINGS: dict[DataFormat, list[str]] = {
    DataFormat.CHATML: ["messages"],
    DataFormat.ALPACA: ["instruction", "output"],
    DataFormat.SHAREGPT: ["conversations"],
    DataFormat.DPO_PAIRS: ["prompt", "chosen", "rejected"],
    DataFormat.COMPLETION: ["text"],
    DataFormat.CODE_ALPACA: ["instruction", "output"],
    DataFormat.KTO: ["prompt", "completion", "label"],
    DataFormat.TRIPLET: ["anchor", "positive", "negative"],
    DataFormat.SCORED_PAIR: ["sentence1", "sentence2", "score"],
    DataFormat.CONLL: ["tokens", "ner_tags"],
    DataFormat.ARTICLE_SUMMARY: ["article", "summary"],
    DataFormat.PARALLEL_CORPUS: ["source", "target"],
    DataFormat.SQUAD: ["context", "question", "answers"],
}

# Optional columns per format
_OPTIONAL_COLUMNS: dict[DataFormat, list[str]] = {
    DataFormat.ALPACA: ["input"],
    DataFormat.CHATML: [],
    DataFormat.SHAREGPT: [],
    DataFormat.DPO_PAIRS: [],
    DataFormat.COMPLETION: [],
    DataFormat.CODE_ALPACA: ["language"],
    DataFormat.KTO: [],
    DataFormat.TRIPLET: [],
    DataFormat.SCORED_PAIR: [],
    DataFormat.CONLL: ["pos_tags", "chunk_tags"],
    DataFormat.ARTICLE_SUMMARY: ["highlights"],
    DataFormat.PARALLEL_CORPUS: ["source_lang", "target_lang"],
    DataFormat.SQUAD: ["id", "title"],
}


def get_required_columns(fmt: DataFormat | str) -> list[str]:
    """Get the required column names for a data format.

    Args:
        fmt: A DataFormat enum value or string name.

    Returns:
        List of required column names.

    Raises:
        ValueError: If the format is not recognized.
    """
    if isinstance(fmt, str):
        try:
            fmt = DataFormat(fmt)
        except ValueError:
            valid = ", ".join(f.value for f in DataFormat)
            raise ValueError(f"Unknown format '{fmt}'. Valid formats: {valid}")

    return _COLUMN_MAPPINGS[fmt]


def get_optional_columns(fmt: DataFormat | str) -> list[str]:
    """Get optional column names for a data format.

    Args:
        fmt: A DataFormat enum value or string name.

    Returns:
        List of optional column names.
    """
    if isinstance(fmt, str):
        fmt = DataFormat(fmt)
    return _OPTIONAL_COLUMNS.get(fmt, [])
