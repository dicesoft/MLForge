# Fix Pre-Existing Test Failures & Skips

## Context

After Phase 4, the test suite shows **1388 passed, 9 failed, 7 skipped**. All 16 are pre-existing issues, but they mask real problems — wrong mock targets, leaked global state, and a source-level bug where optional deps are required even when not needed.

---

## Group 1: 9 Failures — `nibabel` Mock Leak (test ordering poison)

### What the tests verify
- **`test_data.py` (8 tests)**: Load real JSONL fixture files (chat/alpaca/DPO), process them through format-specific processors (ChatML tokenization, Alpaca template formatting, DPO column validation), and verify output columns/markers. These test **core data pipeline correctness**.
- **`test_training_cpu.py` (1 test)**: End-to-end CPU training with TRL SFT — verifies the full training loop produces a model directory.

### Root cause
`test_vision_data.py:13` does `sys.modules["nibabel"] = MagicMock()` at **module level**. This permanently injects a broken mock into the global module cache. When `test_data.py` later runs, the `datasets` library calls `importlib.util.find_spec("nibabel")` during import, hits the MagicMock (which has no `__spec__`), and raises `ValueError`.

### Fix
**File**: `tests/unit/test_vision_data.py`

Replace the module-level `sys.modules` injection with a **pytest `autouse` fixture** scoped to the module:

```python
# REMOVE line 13:
# sys.modules["nibabel"] = MagicMock()

# ADD fixture at module level:
@pytest.fixture(autouse=True)
def _mock_nibabel(monkeypatch):
    """Scope nibabel mock to this module only — prevents leaking to other tests."""
    monkeypatch.setitem(sys.modules, "nibabel", MagicMock())
```

`monkeypatch.setitem` automatically restores `sys.modules` after each test, preventing cross-module contamination.

**Why this preserves the test's purpose**: The nibabel mock exists so `test_vision_data.py` can import `datasets`-related modules without requiring nibabel installed. The fixture achieves the same goal but cleans up after itself.

---

## Group 2: 5 Skips — Wrong Patch Targets in `estimate_dataset_size` Tests

### What the tests verify
- `test_estimate_from_size_in_bytes`: When `builder.info.size_in_bytes` is set, function returns that value
- `test_estimate_from_splits`: When `size_in_bytes` is None but splits have `num_bytes`, function sums them
- `test_estimate_none_when_no_info`: When no size info exists, function returns None
- `test_estimate_exception_returns_none`: When builder raises, function returns None
- `test_load_hf_tracks_temp_directory`: When loading HF dataset, VisionLoader tracks the temp directory for cleanup

### Root cause
The tests patch the **wrong target**. They do:
```python
patch("forgeml.data.vision_loader.load_dataset_builder", ...)
```

But `estimate_dataset_size` lives in `size_utils.py` and does a **local import**:
```python
from datasets import load_dataset_builder  # inside try/except
```

Since the import is local (not module-level), the correct patch target is `datasets.load_dataset_builder`, not `forgeml.data.vision_loader.load_dataset_builder`. The tests were probably skipped because they failed due to this wrong target, and someone added `@pytest.mark.skip` instead of fixing the patch.

### Fix
**File**: `tests/unit/test_vision_data.py`

For the 4 `TestEstimateDatasetSize` tests:
1. Remove `@pytest.mark.skip` decorators
2. Fix patch target from `forgeml.data.vision_loader.load_dataset_builder` to `datasets.load_dataset_builder`
3. Also need to mock the HfApi fallback path (Stage 2 in `size_utils.py`) to prevent real network calls:
   ```python
   @patch("huggingface_hub.HfApi")
   @patch("datasets.load_dataset_builder")
   def test_estimate_from_size_in_bytes(self, mock_builder_fn, mock_hf):
       mock_builder = MagicMock()
       mock_builder.info.size_in_bytes = 1_500_000_000
       mock_builder_fn.return_value = mock_builder
       size = estimate_dataset_size("test/dataset")
       assert size == 1_500_000_000
   ```

For `test_load_hf_tracks_temp_directory`:
1. Remove `@pytest.mark.skip`
2. This test already patches `_require_datasets` and `extract_images_from_hf_dataset` correctly — it should work once the nibabel leak (Group 1) is fixed. Run it after the nibabel fix and verify. If it still fails, fix the mock setup.

---

## Group 3: 2 Skips — Augmentation Empty-Methods Tests

### What the tests verify
- `TestVisionAugmentation::test_empty_methods_returns_original`: When `methods=[]`, the image should be returned unchanged
- `TestAudioAugmentation::test_empty_methods_returns_original`: When `methods=[]`, the waveform should be returned unchanged

### Root cause — Source-level bug
In `src/forgeml/data/augmentation.py`, the functions check for empty methods **AFTER** importing the optional dependency:

```python
def apply_vision_augmentation(image, config):
    import albumentations  # <-- fails here if not installed
    methods = config.get("methods", [])
    if not methods:
        return image  # <-- never reached
```

This is backwards. If the user passes `methods=[]`, there is **no reason** to require `albumentations` or `audiomentations` — no transforms will be applied. The tests catch this by trying to call the function, getting `DataPipelineError`, and skipping.

### Fix — Two files

**File 1**: `src/forgeml/data/augmentation.py`

Move the empty-methods early return **before** the optional dep import in both functions:

```python
def apply_vision_augmentation(image, config):
    methods = config.get("methods", [])
    if not methods:
        return image  # No transforms needed, no dep required

    try:
        import albumentations as A
    except ImportError:
        raise DataPipelineError("pip install 'forgeml[augmentation]'")
    # ... rest of function
```

Same pattern for `apply_audio_augmentation`.

**File 2**: `tests/unit/test_augmentation.py`

Replace the try/except + `pytest.skip` pattern with a direct assertion, since the function will now work without the optional dep when methods is empty:

```python
def test_empty_methods_returns_original(self):
    image = np.zeros((224, 224, 3), dtype=np.uint8)
    config = {"methods": [], "strength": 0.5, "probability": 0.5}
    from forgeml.data.augmentation import apply_vision_augmentation
    result = apply_vision_augmentation(image, config)
    np.testing.assert_array_equal(result, image)
```

Same for the audio test.

**Why this is the right fix**: The test's purpose is to verify that empty methods = no-op. The source should honor that contract without requiring unnecessary optional deps.

---

## Summary

| # | Tests | Type | Root Cause | Fix | File(s) |
|---|-------|------|-----------|-----|---------|
| 1-9 | 8 data loader/processor + 1 training | FAIL | `nibabel` mock leaks via `sys.modules` at module level | Scope mock with `monkeypatch` fixture | `test_vision_data.py` |
| 10-13 | 4 dataset size estimation | SKIP | Wrong patch target (`vision_loader` instead of `datasets`) + skips hiding the bug | Fix patch targets, remove skip decorators | `test_vision_data.py` |
| 14 | 1 HF temp dir tracking | SKIP | Likely broke due to nibabel leak, skip added | Remove skip, verify after nibabel fix | `test_vision_data.py` |
| 15-16 | 2 augmentation empty-methods | SKIP | Source imports optional dep before checking if it's needed | Move early return before import in source | `augmentation.py` + `test_augmentation.py` |

### Files to modify
- `tests/unit/test_vision_data.py` — nibabel fixture, fix 5 patch targets, remove 5 skip decorators
- `src/forgeml/data/augmentation.py` — move early return before import (2 functions)
- `tests/unit/test_augmentation.py` — remove try/except skip pattern (2 tests)

### Expected outcome
**1404 passed, 0 failed, 0 skipped** — every test exercises its intended logic.

### Verification
```bash
# Run full suite — should be 1404 passed, 0 failed, 0 skipped
python -m pytest tests/ -v --tb=short

# Run previously-failing tests to confirm fix
python -m pytest tests/unit/test_data.py tests/integration/test_training_cpu.py -v

# Run previously-skipped tests to confirm fix
python -m pytest tests/unit/test_vision_data.py::TestEstimateDatasetSize -v
python -m pytest tests/unit/test_augmentation.py -v

# Run in randomized order to verify no ordering dependencies
python -m pytest tests/ -v --tb=short -p randomly
```
