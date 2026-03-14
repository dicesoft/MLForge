"""Audio evaluation metrics — WER and CER calculation."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class AudioEvalResult:
    """Result of audio evaluation."""

    wer: float = 0.0
    cer: float = 0.0
    num_samples: int = 0
    duration_seconds: float = 0.0


def compute_wer(references: list[str], hypotheses: list[str]) -> float:
    """Compute Word Error Rate (WER) between references and hypotheses.

    WER = (S + D + I) / N where S=substitutions, D=deletions,
    I=insertions, N=total words in reference.

    Args:
        references: List of reference transcription strings.
        hypotheses: List of hypothesis transcription strings.

    Returns:
        WER as a float (0.0 = perfect, 1.0 = all wrong).
    """
    if not references:
        return 0.0

    total_errors = 0
    total_words = 0

    for ref, hyp in zip(references, hypotheses):
        ref_words = ref.strip().split()
        hyp_words = hyp.strip().split()
        total_words += len(ref_words)
        total_errors += _edit_distance(ref_words, hyp_words)

    if total_words == 0:
        return 0.0

    return total_errors / total_words


def compute_cer(references: list[str], hypotheses: list[str]) -> float:
    """Compute Character Error Rate (CER) between references and hypotheses.

    CER = (S + D + I) / N where S=substitutions, D=deletions,
    I=insertions, N=total characters in reference.

    Args:
        references: List of reference transcription strings.
        hypotheses: List of hypothesis transcription strings.

    Returns:
        CER as a float (0.0 = perfect, 1.0 = all wrong).
    """
    if not references:
        return 0.0

    total_errors = 0
    total_chars = 0

    for ref, hyp in zip(references, hypotheses):
        ref_chars = list(ref.strip())
        hyp_chars = list(hyp.strip())
        total_chars += len(ref_chars)
        total_errors += _edit_distance(ref_chars, hyp_chars)

    if total_chars == 0:
        return 0.0

    return total_errors / total_chars


def _edit_distance(ref: list[Any], hyp: list[Any]) -> int:
    """Compute Levenshtein edit distance between two sequences.

    Args:
        ref: Reference sequence.
        hyp: Hypothesis sequence.

    Returns:
        Edit distance (number of insertions, deletions, substitutions).
    """
    n = len(ref)
    m = len(hyp)

    # Use two rows for space efficiency
    prev = list(range(m + 1))
    curr = [0] * (m + 1)

    for i in range(1, n + 1):
        curr[0] = i
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                curr[j] = prev[j - 1]
            else:
                curr[j] = 1 + min(prev[j], curr[j - 1], prev[j - 1])
        prev, curr = curr, prev

    return prev[m]
