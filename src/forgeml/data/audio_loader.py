"""Audio data loading, resampling, and validation.

Handles local audio files (wav, mp3, flac, ogg) and HuggingFace Hub
audio datasets. Heavy dependencies (librosa, soundfile, torchaudio,
datasets) are lazy-imported.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from forgeml.exceptions import AudioError, ConfigError

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a"}


@dataclass
class AudioStats:
    """Statistics about a loaded audio dataset."""

    total_files: int = 0
    valid_files: int = 0
    corrupt_files: int = 0
    filtered_by_duration: int = 0
    total_duration_seconds: float = 0.0
    avg_duration_seconds: float = 0.0
    sample_rate: int = 0
    corrupt_file_paths: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class AudioLoader:
    """Loader for audio datasets.

    Supports loading from local directories and HuggingFace Hub datasets.
    Handles resampling, duration filtering, and corrupt file detection.
    """

    def load_audio_data(
        self,
        *,
        path: str | None = None,
        dataset_name: str | None = None,
        dataset_subset: str | None = None,
        split: str = "train",
        sample_rate: int = 16000,
        max_duration: float = 30.0,
        min_duration: float = 0.5,
        max_samples: int | None = None,
        streaming: bool = False,
        language: str | None = None,
        trust_remote_code: bool = False,
    ) -> dict[str, Any]:
        """Load an audio dataset from local path or HuggingFace Hub.

        Args:
            path: Path to local audio directory or file listing.
            dataset_name: HuggingFace Hub dataset name.
            dataset_subset: HuggingFace dataset subset/config.
            split: Dataset split to load.
            sample_rate: Target sample rate for resampling (default: 16000).
            max_duration: Maximum audio duration in seconds (default: 30.0).
            min_duration: Minimum audio duration in seconds (default: 0.5).
            max_samples: Maximum number of samples to load.
            streaming: Whether to use streaming mode for HF datasets.
            language: Language filter for multilingual datasets.

        Returns:
            Dict with keys:
                - "audio": list of audio arrays (numpy)
                - "sample_rates": list of sample rates
                - "transcriptions": list of transcription strings (for ASR)
                - "labels": list of labels (for classification)
                - "stats": AudioStats object

        Raises:
            AudioError: If audio files cannot be loaded or resampled.
            ConfigError: If neither path nor dataset_name is provided.
        """
        if path:
            return self._load_local(
                path=path,
                sample_rate=sample_rate,
                max_duration=max_duration,
                min_duration=min_duration,
                max_samples=max_samples,
            )
        elif dataset_name:
            return self._load_hf(
                dataset_name=dataset_name,
                dataset_subset=dataset_subset,
                split=split,
                sample_rate=sample_rate,
                max_duration=max_duration,
                min_duration=min_duration,
                max_samples=max_samples,
                streaming=streaming,
                language=language,
                trust_remote_code=trust_remote_code,
            )
        else:
            raise ConfigError(
                "Audio dataset configuration must specify either 'path' (local) "
                "or 'name' (HuggingFace Hub)."
            )

    def _load_local(
        self,
        *,
        path: str,
        sample_rate: int,
        max_duration: float,
        min_duration: float,
        max_samples: int | None,
    ) -> dict[str, Any]:
        """Load audio files from a local directory."""
        try:
            import librosa
        except ImportError as exc:
            raise AudioError(
                f"Missing required package: {exc}. Install with: pip install 'forgeml[audio]'"
            ) from exc

        audio_dir = Path(path)
        if not audio_dir.exists():
            raise AudioError(f"Audio path does not exist: {audio_dir}")

        # Collect audio files
        audio_files: list[Path] = []
        if audio_dir.is_file():
            audio_files = [audio_dir]
        else:
            for ext in SUPPORTED_AUDIO_EXTENSIONS:
                audio_files.extend(audio_dir.rglob(f"*{ext}"))
            audio_files.sort()

        if not audio_files:
            raise AudioError(
                f"No audio files found in {audio_dir}. "
                f"Supported formats: {', '.join(SUPPORTED_AUDIO_EXTENSIONS)}"
            )

        stats = AudioStats(total_files=len(audio_files), sample_rate=sample_rate)
        audio_arrays: list[Any] = []
        transcriptions: list[str] = []
        labels: list[str] = []

        for audio_path in audio_files:
            if max_samples and len(audio_arrays) >= max_samples:
                break

            try:
                waveform, sr = librosa.load(str(audio_path), sr=sample_rate, mono=True)
            except Exception as exc:
                logger.warning("Corrupt audio file %s: %s", audio_path, exc)
                stats.corrupt_files += 1
                stats.corrupt_file_paths.append(str(audio_path))
                continue

            duration = len(waveform) / sample_rate
            if duration < min_duration or duration > max_duration:
                stats.filtered_by_duration += 1
                continue

            audio_arrays.append(waveform)
            stats.total_duration_seconds += duration
            stats.valid_files += 1

            # Try to extract label from parent directory name
            label = audio_path.parent.name
            if label != audio_dir.name:
                labels.append(label)

        if not audio_arrays:
            raise AudioError(
                f"No valid audio files after filtering. "
                f"Total: {stats.total_files}, corrupt: {stats.corrupt_files}, "
                f"filtered by duration: {stats.filtered_by_duration}"
            )

        stats.avg_duration_seconds = (
            stats.total_duration_seconds / stats.valid_files if stats.valid_files > 0 else 0.0
        )

        if stats.corrupt_files > 0:
            stats.warnings.append(f"{stats.corrupt_files} corrupt audio files were skipped.")
        if stats.filtered_by_duration > 0:
            stats.warnings.append(
                f"{stats.filtered_by_duration} files filtered by duration "
                f"(min={min_duration}s, max={max_duration}s)."
            )

        return {
            "audio": audio_arrays,
            "sample_rates": [sample_rate] * len(audio_arrays),
            "transcriptions": transcriptions,
            "labels": labels,
            "stats": stats,
        }

    def _load_hf(
        self,
        *,
        dataset_name: str,
        dataset_subset: str | None,
        split: str,
        sample_rate: int,
        max_duration: float,
        min_duration: float,
        max_samples: int | None,
        streaming: bool,
        language: str | None,
        trust_remote_code: bool = False,
    ) -> dict[str, Any]:
        """Load audio data from HuggingFace Hub."""
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise AudioError(
                f"Missing required package: {exc}. Install with: pip install datasets"
            ) from exc

        try:
            import librosa
            import numpy as np
        except ImportError as exc:
            raise AudioError(
                f"Missing required package: {exc}. Install with: pip install 'forgeml[audio]'"
            ) from exc

        try:
            ds_kwargs: dict[str, Any] = {
                "path": dataset_name,
                "split": split,
                "streaming": streaming,
                "trust_remote_code": trust_remote_code,
            }
            if dataset_subset:
                ds_kwargs["name"] = dataset_subset
            dataset = load_dataset(**ds_kwargs)
        except Exception as exc:
            raise AudioError(f"Failed to load HF dataset '{dataset_name}': {exc}") from exc

        stats = AudioStats(sample_rate=sample_rate)
        audio_arrays: list[Any] = []
        transcriptions: list[str] = []
        labels: list[str] = []

        for i, sample in enumerate(dataset):
            if max_samples and len(audio_arrays) >= max_samples:
                break
            stats.total_files += 1

            # Filter by language if specified
            if language and sample.get("language"):
                if sample["language"] != language:
                    continue

            # Extract audio data
            audio_data = sample.get("audio")
            if audio_data is None:
                stats.corrupt_files += 1
                continue

            try:
                if isinstance(audio_data, dict):
                    waveform = np.array(audio_data["array"], dtype=np.float32)
                    sr = audio_data.get("sampling_rate", sample_rate)
                else:
                    waveform = np.array(audio_data, dtype=np.float32)
                    sr = sample_rate

                # Resample if needed
                if sr != sample_rate:
                    waveform = librosa.resample(waveform, orig_sr=sr, target_sr=sample_rate)

                duration = len(waveform) / sample_rate
                if duration < min_duration or duration > max_duration:
                    stats.filtered_by_duration += 1
                    continue

                audio_arrays.append(waveform)
                stats.total_duration_seconds += duration
                stats.valid_files += 1

                # Extract transcription or label
                text = (
                    sample.get("sentence")
                    or sample.get("text")
                    or sample.get("transcription")
                    or ""
                )
                transcriptions.append(str(text))

                label = sample.get("label")
                if label is not None:
                    labels.append(str(label))

            except Exception as exc:
                logger.warning("Error processing sample %d: %s", i, exc)
                stats.corrupt_files += 1

        if not audio_arrays:
            raise AudioError(f"No valid audio samples from '{dataset_name}' after filtering.")

        stats.avg_duration_seconds = (
            stats.total_duration_seconds / stats.valid_files if stats.valid_files > 0 else 0.0
        )

        if stats.corrupt_files > 0:
            stats.warnings.append(
                f"{stats.corrupt_files} corrupt or unreadable samples were skipped."
            )
        if stats.filtered_by_duration > 0:
            stats.warnings.append(
                f"{stats.filtered_by_duration} samples filtered by duration "
                f"(min={min_duration}s, max={max_duration}s)."
            )

        return {
            "audio": audio_arrays,
            "sample_rates": [sample_rate] * len(audio_arrays),
            "transcriptions": transcriptions,
            "labels": labels,
            "stats": stats,
        }
