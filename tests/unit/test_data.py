"""Unit tests for the data layer."""

from __future__ import annotations

from pathlib import Path

import pytest

from forgeml.data.formats import DataFormat, get_optional_columns, get_required_columns
from forgeml.data.validation import DatasetStats, validate_dataset
from forgeml.exceptions import ConfigError

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures" / "datasets"


# --- Format tests ---


class TestDataFormat:
    def test_enum_values(self) -> None:
        assert DataFormat.CHATML.value == "chatml"
        assert DataFormat.ALPACA.value == "alpaca"
        assert DataFormat.SHAREGPT.value == "sharegpt"
        assert DataFormat.DPO_PAIRS.value == "dpo_pairs"
        assert DataFormat.COMPLETION.value == "completion"

    def test_get_required_columns_chatml(self) -> None:
        cols = get_required_columns(DataFormat.CHATML)
        assert "messages" in cols

    def test_get_required_columns_alpaca(self) -> None:
        cols = get_required_columns(DataFormat.ALPACA)
        assert "instruction" in cols
        assert "output" in cols

    def test_get_required_columns_dpo(self) -> None:
        cols = get_required_columns(DataFormat.DPO_PAIRS)
        assert "prompt" in cols
        assert "chosen" in cols
        assert "rejected" in cols

    def test_get_required_columns_completion(self) -> None:
        cols = get_required_columns(DataFormat.COMPLETION)
        assert "text" in cols

    def test_get_required_columns_sharegpt(self) -> None:
        cols = get_required_columns(DataFormat.SHAREGPT)
        assert "conversations" in cols

    def test_get_required_columns_from_string(self) -> None:
        cols = get_required_columns("chatml")
        assert "messages" in cols

    def test_get_required_columns_invalid_format(self) -> None:
        with pytest.raises(ValueError, match="Unknown format"):
            get_required_columns("invalid_format")

    def test_get_optional_columns_alpaca(self) -> None:
        cols = get_optional_columns(DataFormat.ALPACA)
        assert "input" in cols

    def test_get_optional_columns_chatml_empty(self) -> None:
        cols = get_optional_columns(DataFormat.CHATML)
        assert cols == []


# --- Validation tests ---


class TestDataValidation:
    def _make_mock_dataset(
        self,
        columns: dict[str, list],
        num_samples: int | None = None,
    ):
        """Create a mock dataset-like object for testing."""

        class MockDataset:
            def __init__(self, data: dict[str, list]) -> None:
                self._data = data
                self.column_names = list(data.keys())

            def __len__(self) -> int:
                if not self._data:
                    return 0
                return len(next(iter(self._data.values())))

            def __getitem__(self, idx: int) -> dict:
                return {k: v[idx] for k, v in self._data.items()}

        return MockDataset(columns)

    def test_validate_chatml_valid(self) -> None:
        ds = self._make_mock_dataset({"messages": [[{"role": "user", "content": "hi"}]] * 5})
        stats = validate_dataset(ds, DataFormat.CHATML)
        assert stats.num_samples == 5
        assert stats.empty_samples == 0

    def test_validate_alpaca_valid(self) -> None:
        ds = self._make_mock_dataset(
            {
                "instruction": ["Write code"] * 5,
                "input": [""] * 5,
                "output": ["print('hi')"] * 5,
            }
        )
        stats = validate_dataset(ds, DataFormat.ALPACA)
        assert stats.num_samples == 5

    def test_validate_dpo_valid(self) -> None:
        ds = self._make_mock_dataset(
            {
                "prompt": ["question"] * 5,
                "chosen": ["good answer"] * 5,
                "rejected": ["bad answer"] * 5,
            }
        )
        stats = validate_dataset(ds, DataFormat.DPO_PAIRS)
        assert stats.num_samples == 5

    def test_validate_missing_columns(self) -> None:
        ds = self._make_mock_dataset({"wrong_col": ["data"] * 5})
        with pytest.raises(ConfigError, match="missing required columns"):
            validate_dataset(ds, DataFormat.CHATML)

    def test_validate_empty_dataset(self) -> None:
        ds = self._make_mock_dataset({"messages": []})
        stats = validate_dataset(ds, DataFormat.CHATML)
        assert stats.num_samples == 0
        assert any("empty" in w.lower() for w in stats.warnings)

    def test_validate_with_empty_samples(self) -> None:
        ds = self._make_mock_dataset(
            {"messages": [None, [{"role": "user", "content": "hi"}], None]}
        )
        stats = validate_dataset(ds, DataFormat.CHATML)
        assert stats.empty_samples == 2

    def test_validate_small_dataset_warning(self) -> None:
        ds = self._make_mock_dataset({"messages": [[{"role": "user", "content": "hi"}]] * 5})
        stats = validate_dataset(ds, DataFormat.CHATML)
        assert any("small" in w.lower() for w in stats.warnings)

    def test_validate_unknown_format(self) -> None:
        ds = self._make_mock_dataset({"text": ["hello"]})
        with pytest.raises(ConfigError, match="Unknown format"):
            validate_dataset(ds, "nonexistent_format")

    def test_validate_completion_valid(self) -> None:
        ds = self._make_mock_dataset({"text": ["Hello world"] * 10})
        stats = validate_dataset(ds, DataFormat.COMPLETION)
        assert stats.num_samples == 10
        assert stats.avg_text_length > 0

    def test_dataset_stats_defaults(self) -> None:
        stats = DatasetStats()
        assert stats.num_samples == 0
        assert stats.num_columns == 0
        assert stats.column_names == []
        assert stats.empty_samples == 0
        assert stats.avg_text_length == 0.0
        assert stats.warnings == []


# --- Loader tests (with local fixtures) ---


class TestDataLoader:
    @pytest.fixture
    def chat_fixture(self) -> Path:
        return FIXTURES_DIR / "tiny_chat.jsonl"

    @pytest.fixture
    def alpaca_fixture(self) -> Path:
        return FIXTURES_DIR / "tiny_alpaca.jsonl"

    @pytest.fixture
    def dpo_fixture(self) -> Path:
        return FIXTURES_DIR / "tiny_dpo.jsonl"

    def test_fixture_files_exist(
        self, chat_fixture: Path, alpaca_fixture: Path, dpo_fixture: Path
    ) -> None:
        assert chat_fixture.exists()
        assert alpaca_fixture.exists()
        assert dpo_fixture.exists()

    def test_load_local_jsonl_chat(self, chat_fixture: Path) -> None:
        pytest.importorskip("datasets")
        from forgeml.config.models import DatasetConfig
        from forgeml.data.loader import load_training_data

        config = DatasetConfig(path=str(chat_fixture), format="chatml")
        ds = load_training_data(config)
        assert len(ds) == 10
        assert "messages" in ds.column_names

    def test_load_local_jsonl_alpaca(self, alpaca_fixture: Path) -> None:
        pytest.importorskip("datasets")
        from forgeml.config.models import DatasetConfig
        from forgeml.data.loader import load_training_data

        config = DatasetConfig(path=str(alpaca_fixture), format="alpaca")
        ds = load_training_data(config)
        assert len(ds) == 10
        assert "instruction" in ds.column_names
        assert "output" in ds.column_names

    def test_load_local_jsonl_dpo(self, dpo_fixture: Path) -> None:
        pytest.importorskip("datasets")
        from forgeml.config.models import DatasetConfig
        from forgeml.data.loader import load_training_data

        config = DatasetConfig(path=str(dpo_fixture), format="dpo_pairs")
        ds = load_training_data(config)
        assert len(ds) == 10
        assert "prompt" in ds.column_names
        assert "chosen" in ds.column_names
        assert "rejected" in ds.column_names

    def test_load_missing_file(self) -> None:
        pytest.importorskip("datasets")
        from forgeml.config.models import DatasetConfig
        from forgeml.data.loader import load_training_data
        from forgeml.exceptions import ConfigError

        config = DatasetConfig(path=None, name=None)
        with pytest.raises(ConfigError, match="must specify"):
            load_training_data(config)

    def test_load_unsupported_extension(self, tmp_path: Path) -> None:
        pytest.importorskip("datasets")
        from forgeml.config.models import DatasetConfig
        from forgeml.data.loader import load_training_data
        from forgeml.exceptions import ConfigError

        bad_file = tmp_path / "data.xyz"
        bad_file.write_text("some data")
        config = DatasetConfig(path=str(bad_file))
        with pytest.raises(ConfigError, match="Unsupported file format"):
            load_training_data(config)


# --- Processor tests ---


class TestDataProcessors:
    def _make_mock_dataset(self, columns: dict[str, list]):
        """Helper to create a mock dataset."""

        class MockCol:
            def __init__(self, data: dict[str, list]) -> None:
                self._data = data
                self.column_names = list(data.keys())

            def __len__(self) -> int:
                if not self._data:
                    return 0
                return len(next(iter(self._data.values())))

            def __getitem__(self, idx: int) -> dict:
                return {k: v[idx] for k, v in self._data.items()}

            def map(self, func, remove_columns=None, desc=None, **kwargs):
                results: dict[str, list] = {}
                for i in range(len(self)):
                    row = func(self[i])
                    for k, v in row.items():
                        results.setdefault(k, []).append(v)
                return MockCol(results)

            def rename_column(self, old: str, new: str):
                data = dict(self._data)
                data[new] = data.pop(old)
                return MockCol(data)

        return MockCol(columns)

    def test_process_chatml(self) -> None:
        from forgeml.data.processors import _process_chatml

        ds = self._make_mock_dataset(
            {
                "messages": [
                    [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
                ]
            }
        )
        # Create a minimal config mock
        from unittest.mock import MagicMock

        config = MagicMock()
        config.training.max_seq_length = 2048
        result = _process_chatml(ds, config)
        assert "text" in result.column_names
        assert "<|im_start|>" in result[0]["text"]

    def test_process_alpaca(self) -> None:
        from forgeml.data.processors import _process_alpaca

        ds = self._make_mock_dataset(
            {
                "instruction": ["Explain X"],
                "input": [""],
                "output": ["X is a letter"],
            }
        )
        from unittest.mock import MagicMock

        config = MagicMock()
        config.training.max_seq_length = 2048
        result = _process_alpaca(ds, config)
        assert "text" in result.column_names
        assert "### Instruction:" in result[0]["text"]

    def test_process_alpaca_with_input(self) -> None:
        from forgeml.data.processors import _process_alpaca

        ds = self._make_mock_dataset(
            {
                "instruction": ["Translate this"],
                "input": ["Hello"],
                "output": ["Hola"],
            }
        )
        from unittest.mock import MagicMock

        config = MagicMock()
        config.training.max_seq_length = 2048
        result = _process_alpaca(ds, config)
        text = result[0]["text"]
        assert "### Input:" in text
        assert "Hello" in text

    def test_process_dpo(self) -> None:
        from forgeml.data.processors import _process_dpo

        ds = self._make_mock_dataset(
            {
                "prompt": ["What?"],
                "chosen": ["Good answer"],
                "rejected": ["Bad answer"],
            }
        )
        from unittest.mock import MagicMock

        config = MagicMock()
        result = _process_dpo(ds, config)
        assert "prompt" in result.column_names
        assert "chosen" in result.column_names
        assert "rejected" in result.column_names

    def test_process_dpo_missing_columns(self) -> None:
        from forgeml.data.processors import _process_dpo
        from forgeml.exceptions import ConfigError

        ds = self._make_mock_dataset(
            {
                "prompt": ["What?"],
                "answer": ["Something"],
            }
        )
        from unittest.mock import MagicMock

        config = MagicMock()
        with pytest.raises(ConfigError, match="missing required columns"):
            _process_dpo(ds, config)

    def test_process_completion(self) -> None:
        from forgeml.data.processors import _process_completion

        ds = self._make_mock_dataset({"text": ["Hello world"]})
        from unittest.mock import MagicMock

        config = MagicMock()
        config.dataset.columns = None
        result = _process_completion(ds, config)
        assert "text" in result.column_names


# ---------------------------------------------------------------------------
# Phase 2a new data format tests (Task #39)
# ---------------------------------------------------------------------------


class TestPhase2DataFormats:
    """Tests for new data formats: code_alpaca, kto, triplet, scored_pair."""

    def test_code_alpaca_enum_value(self) -> None:
        assert DataFormat.CODE_ALPACA.value == "code_alpaca"

    def test_kto_enum_value(self) -> None:
        assert DataFormat.KTO.value == "kto"

    def test_triplet_enum_value(self) -> None:
        assert DataFormat.TRIPLET.value == "triplet"

    def test_scored_pair_enum_value(self) -> None:
        assert DataFormat.SCORED_PAIR.value == "scored_pair"

    def test_code_alpaca_required_columns(self) -> None:
        cols = get_required_columns(DataFormat.CODE_ALPACA)
        assert "instruction" in cols
        assert "output" in cols

    def test_code_alpaca_optional_columns(self) -> None:
        cols = get_optional_columns(DataFormat.CODE_ALPACA)
        assert "language" in cols

    def test_kto_required_columns(self) -> None:
        cols = get_required_columns(DataFormat.KTO)
        assert "prompt" in cols
        assert "completion" in cols
        assert "label" in cols

    def test_kto_optional_columns_empty(self) -> None:
        cols = get_optional_columns(DataFormat.KTO)
        assert cols == []

    def test_triplet_required_columns(self) -> None:
        cols = get_required_columns(DataFormat.TRIPLET)
        assert "anchor" in cols
        assert "positive" in cols
        assert "negative" in cols

    def test_triplet_optional_columns_empty(self) -> None:
        cols = get_optional_columns(DataFormat.TRIPLET)
        assert cols == []

    def test_scored_pair_required_columns(self) -> None:
        cols = get_required_columns(DataFormat.SCORED_PAIR)
        assert "sentence1" in cols
        assert "sentence2" in cols
        assert "score" in cols

    def test_scored_pair_optional_columns_empty(self) -> None:
        cols = get_optional_columns(DataFormat.SCORED_PAIR)
        assert cols == []

    def test_code_alpaca_from_string(self) -> None:
        cols = get_required_columns("code_alpaca")
        assert "instruction" in cols
        assert "output" in cols

    def test_kto_from_string(self) -> None:
        cols = get_required_columns("kto")
        assert "prompt" in cols
        assert "completion" in cols
        assert "label" in cols

    def test_triplet_from_string(self) -> None:
        cols = get_required_columns("triplet")
        assert "anchor" in cols

    def test_scored_pair_from_string(self) -> None:
        cols = get_required_columns("scored_pair")
        assert "sentence1" in cols
