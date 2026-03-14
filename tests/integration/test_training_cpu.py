"""Integration test — TRL SFT on CPU with a tiny model.

This test requires torch, transformers, trl, and datasets installed.
Mark with @pytest.mark.integration so it can be skipped in CI without GPU.
Completes in ~30s on a modern CPU.
"""

from __future__ import annotations

from pathlib import Path

import pytest

# Mark entire module as integration
pytestmark = pytest.mark.integration

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures" / "datasets"


@pytest.fixture
def tiny_chat_path() -> Path:
    return FIXTURES_DIR / "tiny_chat.jsonl"


@pytest.fixture
def output_dir(tmp_path: Path) -> Path:
    return tmp_path / "output"


@pytest.mark.integration
def test_trl_sft_cpu_training(tiny_chat_path: Path, output_dir: Path) -> None:
    """Full pipeline: load config -> load data -> train -> save on CPU."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("trl")
    pytest.importorskip("datasets")

    from forgeml.backends.trl import TRLSFTBackend
    from forgeml.config.models import (
        DatasetConfig,
        ForgeConfig,
        ModelConfig,
        MonitoringConfig,
        OutputConfig,
        TaskConfig,
        TrainingConfig,
    )
    from forgeml.data.loader import load_training_data
    from forgeml.data.processors import process_dataset
    from forgeml.data.validation import validate_dataset

    # Build config for tiny model on CPU
    config = ForgeConfig(
        task=TaskConfig(type="text/chat"),
        backend="trl",
        model=ModelConfig(
            name="sshleifer/tiny-gpt2",
            quantization=None,
            dtype=None,
            trust_remote_code=False,
            max_seq_length=128,
        ),
        training=TrainingConfig(
            epochs=1,
            batch_size=2,
            learning_rate=5e-4,
            max_seq_length=128,
            gradient_accumulation_steps=1,
            warmup_steps=0,
            weight_decay=0.0,
            lr_scheduler="linear",
            seed=42,
        ),
        dataset=DatasetConfig(
            path=str(tiny_chat_path),
            format="chatml",
        ),
        output=OutputConfig(
            dir=str(output_dir),
            save_steps=999,  # Don't save intermediate checkpoints
            save_total_limit=1,
        ),
        monitoring=MonitoringConfig(
            tensorboard=False,
            log_steps=1,
        ),
    )

    # Load data
    dataset = load_training_data(config.dataset)
    assert len(dataset) == 10

    # Validate
    stats = validate_dataset(dataset, "chatml")
    assert stats.num_samples == 10

    # Process
    dataset = process_dataset(dataset, config)
    assert "text" in dataset.column_names

    # Train
    backend = TRLSFTBackend()
    if not backend.check_requirements():
        pytest.skip("TRL backend requirements not met")

    result = backend.train(config=config, dataset=dataset, callbacks=[])

    # Verify results
    assert result.model_path
    assert Path(result.model_path).exists()
    assert result.duration_seconds > 0
    assert result.run_id
    assert "train_loss" in result.metrics
    assert result.metrics["train_loss"] >= 0
