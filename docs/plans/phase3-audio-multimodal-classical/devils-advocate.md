# Phase 3 Devil's Advocate Review

## Audio, Multimodal, Classical ML, Data Pipeline, Hyperparameter Search, Pipeline Runner

---

## Executive Summary

Phase 3 as currently scoped is **the most dangerous phase in ForgeML's roadmap**. It attempts to introduce three entirely new modalities (audio, multimodal, tabular/classical ML), a data versioning layer (DVC), a data quality system (Cleanlab), a hyperparameter optimization framework (Optuna), a data augmentation pipeline, a new evaluation toolkit (VLMEvalKit), and a pipeline orchestration engine (`forge run`) -- all within a single phase.

**Top 5 Risks:**

1. **Scope is 2-3x larger than Phase 2** -- Phase 2 was already ambitious; Phase 3 adds more backends, more data loaders, more config surface area, and an entirely new execution model (pipelines).
2. **Licensing landmines** -- Coqui TTS (MPL-2.0) requires careful file-level separation. Ultralytics (AGPL-3.0, already present) sets a precedent but AGPL is still risky for an MIT project. (Note: Cleanlab is Apache-2.0, not a concern.)
3. **Classical ML is a different universe** -- sklearn/XGBoost/Prophet have fundamentally different data formats, serialization, evaluation metrics, and training paradigms compared to deep learning. Forcing them into the existing `BaseBackend.train()` interface will produce awkward abstractions.
4. **The pipeline runner is a product unto itself** -- DAG execution with dependency resolution, conditional steps, error handling, retry logic, and partial re-runs is essentially building a workflow engine. This should not be a side feature.
5. **Cross-platform audio is fragile** -- Native audio library dependencies (libsndfile, ffmpeg, platform-specific codecs) create installation failures that are difficult to debug and reproduce.

---

## Licensing Analysis

### Cleanlab: Apache-2.0 -- LOW RISK

Cleanlab is licensed under **Apache-2.0** (verified at https://github.com/cleanlab/cleanlab). Apache-2.0 is a permissive license fully compatible with MIT.

- ForgeML is **MIT licensed** (`pyproject.toml` line 10: `license = "MIT"`).
- Apache-2.0 allows commercial use, modification, and distribution with minimal obligations (attribution only).
- Cleanlab can be safely imported as an optional dependency without license concerns.
- **Risk level**: LOW. No legal exposure. Safe to include in Phase 3c.

### Coqui TTS: MPL-2.0 -- MODERATE RISK

- MPL-2.0 is file-level copyleft. Any **modifications** to Coqui's source files must be released under MPL-2.0, but surrounding code can remain MIT.
- Since ForgeML only imports Coqui (not modifying its files), this is generally safe, but:
  - The backend module itself does not become MPL.
  - However, some legal interpretations of "linked work" may differ.
  - Coqui TTS has been **effectively abandoned** (Coqui AI shut down in 2023). The library is now community-maintained with uncertain future. Consider SpeechBrain (Apache 2.0) or Bark (MIT) instead.
- **Risk level**: MODERATE. MPL-2.0 is workable but Coqui's abandonment is the bigger issue.

### Ultralytics: AGPL-3.0 -- ALREADY PRESENT

- Already in the codebase as an optional dependency. The precedent is set.
- However, each additional AGPL dependency increases the surface area of license risk.
- Users must be clearly warned at install time that `forgeml[ultralytics]` carries AGPL obligations.

### Prophet: MIT -- SAFE, BUT...

- Prophet itself is MIT licensed. However, it depends on `cmdstanpy` / `pystan` which pull in Stan (BSD-3). The dependency chain is complex and platform-sensitive (C++ compilation required on some platforms).
- On Windows, `cmdstanpy` requires a C++ compiler (MSVC) or pre-built binaries.

### Other Dependencies

| Dependency | License | Risk |
|---|---|---|
| scikit-learn | BSD-3 | Safe |
| XGBoost | Apache 2.0 | Safe |
| LightGBM | MIT | Safe |
| CatBoost | Apache 2.0 | Safe |
| Optuna | MIT | Safe |
| DVC | Apache 2.0 | Safe |
| librosa | ISC | Safe |
| soundfile | BSD-3 | Safe (but native dep: libsndfile) |
| audiomentations | MIT | Safe |
| Albumentations | MIT | Safe |
| VLMEvalKit | Apache 2.0 | Safe |

**Recommendation**: Include Cleanlab as an optional dependency in Phase 3c (Apache-2.0, safe). Replace Coqui TTS with SpeechBrain or Bark. Document AGPL implications clearly for Ultralytics.

---

## Scope & Complexity Risks

### Phase 3 vs Phase 2 Size Comparison

| Dimension | Phase 2 | Phase 3 |
|---|---|---|
| New modalities | 0 (extended text + vision) | 3 (audio, multimodal, tabular) |
| New backends | ~5 (PPO, KTO, ORPO, sentence-transformers, diffusers) | ~8+ (Whisper, Coqui, LLaVA, sklearn, XGBoost, LightGBM, CatBoost, Prophet) |
| New data loaders | 1 (vision_loader.py) | 3+ (audio_loader, multimodal_loader, tabular_loader) |
| New config models | Minor additions | Major: audio preprocessing, tabular columns, pipeline DAG, hyperparam search |
| Cross-cutting concerns | None | Optuna (touches ALL backends), DVC (new workflow), pipeline runner (new CLI command) |
| New CLI commands | `forge train vision`, `forge eval`, `forge publish` | `forge train audio`, `forge train multimodal`, `forge train ml`, `forge run`, potentially `forge data augment`, `forge data validate` |

**This is easily 2-3x the scope of Phase 2.** Phase 2 stayed within the deep learning paradigm; Phase 3 spans deep learning, classical ML, and infrastructure tooling.

### Should Classical ML Be Here?

Classical ML (sklearn, XGBoost, Prophet) is a **fundamentally different paradigm**:

- No GPU needed (typically CPU-only)
- No tokenizers, no embeddings, no LoRA
- Different serialization: pickle, joblib, ONNX (but not all sklearn models export to ONNX cleanly)
- Different evaluation: accuracy/F1/AUC/RMSE vs perplexity/BLEU/WER
- Different data: pandas DataFrames, not HuggingFace Datasets
- Different training loop: `model.fit(X, y)` -- no epochs, no batches, no gradient accumulation
- Different hyperparameters: `n_estimators`, `max_depth`, `C`, `gamma` -- none of which map to `TrainingConfig`

**The current `ForgeConfig` model with `TrainingConfig(epochs, batch_size, learning_rate, ...)` is structurally incompatible with classical ML.** You would need to either:
1. Add `extra="allow"` to `TrainingConfig` (breaks validation guarantees)
2. Create entirely separate config models for tabular tasks (config schema explosion)
3. Force classical ML into the DL paradigm with fake "epochs" (bad UX)

**Recommendation**: Consider classical ML as a separate Phase 4 concern, or as a plugin/extension rather than core ForgeML.

### Should the Pipeline Runner Be a Separate Project?

The pipeline runner (`forge run pipeline.yaml`) requires:
- YAML DAG parsing with dependency resolution
- Step execution with proper error handling
- Conditional execution (`when: "evaluate-hf.metrics.mmlu > 0.60"`)
- State management (which steps completed, which failed)
- Partial re-run capability (resume from failure)
- Output artifact passing between steps
- Environment variable management per step

This is a **workflow orchestration engine**. Existing tools like DVC pipelines, Prefect, Airflow, or even Makefile/Just already solve this problem. Building a custom one:
- Adds significant maintenance burden
- Will inevitably be compared to mature tools and found wanting
- Introduces a complex state machine that needs thorough testing

**Recommendation**: Use DVC pipelines (already planned as a dependency) or Prefect for orchestration. Or defer pipeline runner to Phase 5 as a standalone feature.

---

## Technical Risks by Component

### 1. Audio -- Whisper ASR Finetuning

**Risk: MODERATE-HIGH**

- **Data handling**: Audio files are large (WAV files can be 10MB+ per sample). A dataset of 10K samples = 100GB+. Memory management is critical.
- **Sample rate normalization**: Whisper expects 16kHz. Common Voice is 48kHz. Resampling must happen during data loading, not preprocessing (to avoid disk bloat).
- **Variable-length inputs**: Audio samples vary from 0.5s to 30s+. Batching requires padding or bucketing.
- **Feature extraction**: Whisper uses log-Mel spectrograms. The feature extractor must be applied correctly -- incorrect normalization silently degrades performance.
- **WER evaluation**: Word Error Rate requires careful text normalization (punctuation, casing, number words). This is language-specific and error-prone.
- **GPU memory**: Whisper Large V3 is ~3GB. Training with gradient checkpointing on a 16GB GPU is tight.

**What could go wrong:**
- OOM on first batch because audio features are not chunked
- WER calculation fails on non-Latin scripts (Arabic, Chinese)
- Sample rate mismatch causes silent garbage training
- Streaming datasets cannot be easily length-filtered (need to buffer)

### 2. Audio -- Coqui TTS

**Risk: HIGH**

- **Coqui is effectively unmaintained.** Coqui AI ceased operations in 2023. The GitHub repo has sporadic community fixes but no official releases.
- **Complex dependencies**: Coqui TTS depends on specific versions of `torch`, `numpy`, `scipy`, `librosa` that may conflict with ForgeML's other dependencies.
- **Training is complex**: TTS training involves multiple models (vocoder, acoustic model, duration model). The training pipeline is not a simple `model.fit()`.
- **Evaluation is subjective**: There is no simple metric like WER for TTS quality. MOS (Mean Opinion Score) requires human evaluation.

**What could go wrong:**
- Dependency conflicts with torch/numpy versions
- Installation fails on Windows (Coqui has known Windows issues)
- No meaningful automated evaluation metrics
- Users find a half-baked TTS integration worse than no TTS support

**Recommendation**: Replace Coqui with SpeechBrain (Apache 2.0, actively maintained, covers ASR + TTS + speaker ID) or use Bark (MIT, simpler API) for TTS. Or defer TTS to Phase 4 entirely.

### 3. Multimodal -- LLaVA/VLM Finetuning

**Risk: HIGH**

- **VRAM requirements are extreme**: LLaVA-7B with 4-bit quantization needs ~16GB VRAM. LLaVA-13B needs ~24GB. Full precision 7B needs ~32GB. Most consumer GPUs cannot handle this.
- **Mixed data types**: Each training sample contains both an image and text. The data loader must handle:
  - Loading images from disk or URLs
  - Resizing to the vision tower's expected resolution
  - Encoding images through the vision encoder
  - Tokenizing text with special image tokens
  - Padding both modalities correctly
- **Model architecture complexity**: VLMs have a vision encoder, a projection layer, and an LLM. LoRA must be applied to the right modules.
- **GGUF vision export**: Converting VLMs to GGUF produces two files (model.gguf + mmproj.gguf). This requires a separate llama.cpp conversion script (`convert_hf_to_gguf.py` + `convert_image_encoder_to_gguf.py`). These scripts change with every llama.cpp release.

**What could go wrong:**
- Image token alignment breaks during tokenization
- Vision encoder gets accidentally unfrozen, causing catastrophic forgetting
- GGUF conversion fails because llama.cpp's Python scripts changed
- Users run out of VRAM on common hardware (8-16GB GPUs)
- Mixed-type DataLoader causes serialization issues with multiprocessing

### 4. Classical ML -- sklearn/XGBoost/LightGBM/CatBoost

**Risk: MODERATE (scope risk, not technical risk)**

- These libraries are mature and well-tested. The risk is not in the libraries but in **integration design**:
  - `BaseBackend.train()` signature requires `config: ForgeConfig` and `dataset: Any`. For sklearn, "dataset" is a pandas DataFrame, not an HF Dataset.
  - `TrainResult.model_path` assumes a directory of model files. For sklearn, it is a single `.pkl` or `.joblib` file.
  - `LoRAConfig` is meaningless for classical ML. The config schema needs to either ignore it or explicitly exclude it.
  - Evaluation metrics (accuracy, F1, AUC, MAE, RMSE) are different from DL metrics.
  - No concept of "epochs" or "steps" -- training is a single `fit()` call.

**What could go wrong:**
- `ForgeConfig` validation rejects valid classical ML configs because required DL fields are missing
- ONNX export fails for ensemble models (Random Forest, GBMs with certain configurations)
- Pickle serialization of models is a security risk (arbitrary code execution on load)
- Feature preprocessing (scaling, encoding, imputation) is not handled -- users expect it

### 5. Classical ML -- Prophet Time Series

**Risk: MODERATE-HIGH (platform-specific)**

- Prophet depends on `cmdstanpy` which requires a C++ compiler or pre-built Stan binaries.
- On Windows, this means either:
  - Installing MSVC Build Tools (5+ GB download)
  - Using pre-built `cmdstanpy` wheels (which may not exist for all Python versions)
- On macOS ARM (M1/M2/M3), Stan compilation has known issues.
- The Prophet API is very different from sklearn: `model.fit(df)` where `df` must have `ds` and `y` columns.

**What could go wrong:**
- Installation fails on Windows without MSVC
- Installation fails on macOS ARM
- Users confuse Prophet's column naming requirements (`ds`, `y`) with ForgeML's column mapping
- Time series cross-validation (expanding window) is complex to implement correctly

### 6. Data Pipeline -- DVC

**Risk: MODERATE**

- DVC adds a git-lfs-like workflow that many users will not understand or want.
- DVC requires a remote storage backend (S3, GCS, Azure, local). Configuration is non-trivial.
- DVC modifies `.gitignore` and adds `.dvc` files -- this can confuse users who don't understand git.
- DVC and ForgeML will have competing CLI paradigms: `dvc push` vs `forge data push`.

**What could go wrong:**
- DVC initialization conflicts with existing git setup
- Users accidentally commit large files because DVC tracking was not set up correctly
- Remote storage configuration is OS/cloud-specific and hard to automate
- DVC pipelines overlap with the `forge run` pipeline runner

### 7. Data Pipeline -- Cleanlab

**Risk: MODERATE (scope, not license)**

- **License is safe** -- Apache-2.0, fully compatible with MIT. No infection risk.
- Cleanlab is designed for classification data quality. It may not support:
  - Audio data quality checking
  - Multimodal data quality checking
  - Time series data quality checking
- Cleanlab's `find_label_issues()` requires predicted probabilities from a trained model. This creates a chicken-and-egg problem: you need to train first to validate, but you want to validate before training.

**What could go wrong:**
- Cleanlab does not support the data types Phase 3 introduces
- Users expect Cleanlab to work on all data types and are disappointed
- Integration requires training a model just to validate data

### 8. Hyperparameter Search -- Optuna

**Risk: MODERATE-HIGH (cross-cutting complexity)**

- Optuna integration is a **cross-cutting concern** that touches every backend.
- Each backend has different hyperparameters: LoRA rank, learning rate, batch size for DL; `n_estimators`, `max_depth` for GBMs; `changepoint_prior_scale` for Prophet.
- The search space definition must be backend-aware.
- Each trial requires a full training run. For large models, this can take hours per trial.
- Trial pruning (early stopping of bad trials) requires callback integration with every backend's training loop.

**What could go wrong:**
- Optuna integration with custom training loops (diffusers, PPO) is much harder than with HF Trainer
- Users launch 100 trials of a 7B model and run out of disk space
- Trial state management across restarts is complex
- Search space definition in YAML becomes overly complex

### 9. Pipeline Runner

**Risk: HIGH**

- See "Should the Pipeline Runner Be a Separate Project?" above.
- Additional concerns:
  - The `when` conditional (`when: "evaluate-hf.metrics.mmlu > 0.60"`) requires an expression parser. Building a safe expression evaluator is non-trivial (avoid `eval()`).
  - Step output must be passed between steps. How? Files? Environment variables? In-memory? Each has tradeoffs.
  - Error handling for multi-step pipelines is complex: which steps can be retried? Which need rollback?
  - Parallelism: can independent steps run in parallel? This requires threading/multiprocessing.

---

## Cross-Platform Concerns

### Audio on Windows

- `soundfile` requires `libsndfile`. On Linux, it is `apt install libsndfile1`. On macOS, `brew install libsndfile`. On Windows, the Python package bundles it, but **not all codecs are supported** (OGG/FLAC support varies).
- `librosa` depends on `soundfile` and `audioread`. `audioread` falls back to `ffmpeg` for formats not supported by `soundfile`. Users must have `ffmpeg` in PATH.
- `audiomentations` has no native dependencies but some augmentations require `sox` or `ffmpeg`.
- **ForgeML's target audience includes Windows users** (the project uses `triton-windows` in the unsloth extra). Audio support must work on Windows without manual dependency installation.

### Prophet on Windows/macOS

- `cmdstanpy` requires C++ compilation of Stan models. On Windows, this needs MSVC Build Tools.
- On macOS ARM, Stan compilation may fail with certain Xcode versions.
- Pre-built wheels may not be available for Python 3.12+ or ARM platforms.

### Native Dependency Matrix

| Library | Linux | macOS Intel | macOS ARM | Windows |
|---|---|---|---|---|
| soundfile | libsndfile1 | brew install libsndfile | brew install libsndfile | bundled |
| librosa | no native deps | no native deps | no native deps | no native deps |
| audiomentations | optional sox | optional sox | optional sox | optional sox |
| Prophet/cmdstanpy | C++ compiler | C++ compiler | C++ compiler (issues) | MSVC Build Tools |
| Coqui TTS | various | various | untested | known issues |

---

## Dependency Hell

### Current Dependency Count

ForgeML currently has 7 core dependencies and 10 optional dependency groups. Phase 3 would add approximately:

- `audio` extra: `soundfile`, `librosa`, `audiomentations`, `torchaudio` (~4 new deps + transitive)
- `tts` extra: `TTS` (Coqui) or `speechbrain` (~1 + many transitive deps)
- `multimodal` extra: potentially `llava` or direct transformers usage (~0-1 new deps)
- `tabular` extra: `scikit-learn`, `xgboost`, `lightgbm`, `catboost` (~4 new deps)
- `timeseries` extra: `prophet`, `cmdstanpy` (~2 new deps)
- `optuna` extra: `optuna` (~1 + transitive)
- `dvc` extra: `dvc` (~1 + many transitive deps)
- `data-quality` extra: `cleanlab` (~1 + transitive deps, Apache-2.0)
- `augmentation` extra: `albumentations`, `audiomentations`, `nlpaug` (~3 new deps)
- `vlmeval` extra: `vlmeval` (~1 + transitive)

**Total: ~15-20 new optional dependency groups.** This brings the total to potentially 25+ extras.

### Conflict Risks

- **torch version pinning**: Coqui TTS, torchaudio, and the existing backends may require different torch versions.
- **numpy version**: sklearn 1.4+ requires numpy>=1.23. Older Coqui TTS versions may pin numpy<2.0. Phase 3 is entering numpy 2.0 transition territory.
- **scipy version**: Prophet, sklearn, and librosa all depend on scipy with potentially conflicting version ranges.
- **pandas version**: Classical ML backends will need pandas. DVC also depends on pandas. Version conflicts are possible.

### Install Size Impact

A fresh `pip install forgeml[all]` currently installs the core + torch + trl + monitoring extras. If `[all]` is expanded to include Phase 3 dependencies, install size could grow from ~5GB to 15-20GB+.

**Recommendation**: Keep `[all]` as the DL-only meta-extra. Create `[all-ml]` or `[full]` for everything. Or better: do not have an all-inclusive extra at all.

---

## Performance Impact

### Import Time

- ForgeML uses `_discover_backends()` which calls `pkgutil.iter_modules()` on the `backends` package and attempts to import each module.
- Phase 3 adds ~8+ new backend modules. Each import attempt (even if it fails due to missing deps) adds latency.
- Current backends: 7 modules (unsloth, trl, trl_rl, sentence_transformers, vision_classification, ultralytics, diffusers).
- Phase 3 backends: +8 modules (whisper, coqui_tts, llava, sklearn, xgboost, lightgbm, catboost, prophet).
- **Total: 15 backend modules scanned at import time.** Each failed import takes ~1-5ms for the `importlib.import_module()` call and exception handling. Worst case: 15 * 5ms = 75ms overhead just for backend discovery.

### Lazy Import Discipline

CLAUDE.md states: "Heavy imports (torch, transformers, trl, unsloth, diffusers, ultralytics, sentence_transformers, lm_eval, huggingface_hub, optimum) must be lazy-loaded."

Phase 3 must add to this list: `torchaudio`, `TTS` (Coqui), `speechbrain`, `sklearn`, `xgboost`, `lightgbm`, `catboost`, `prophet`, `optuna`, `dvc`, `cleanlab`, `librosa`, `audiomentations`, `albumentations`. **14 additional lazy-load requirements.** Each one is a potential mistake where a developer accidentally imports at module level.

### Memory Pressure

- Audio data loading can consume large amounts of RAM. A single WAV file at 16kHz, 16-bit, 30 seconds = ~1MB raw audio. Loading 10K samples into memory = 10GB.
- VLM training loads images + text, requiring both pixel values and tokenized text in GPU memory simultaneously.
- Classical ML (especially XGBoost/LightGBM) can use significant RAM for large tabular datasets, but this is well-understood.

---

## Alternative Approaches

### 1. Plugin Architecture Instead of Monolith

Instead of adding all Phase 3 features to the core package, consider a plugin system:

```
forgeml              # Core: config, CLI, backend registry, text/vision
forgeml-audio        # Audio backends (Whisper, SpeechBrain)
forgeml-tabular      # Classical ML backends (sklearn, XGBoost, etc.)
forgeml-pipeline     # Pipeline runner
```

**Pros**: Cleaner separation, independent versioning, no license contamination, smaller install size.
**Cons**: More complex distribution, cross-plugin coordination, plugin discovery mechanism needed.

### 2. Use Existing Pipeline Tools

Instead of building `forge run`, integrate with:
- **DVC pipelines** (already a Phase 3 dependency): `dvc.yaml` defines DAGs natively.
- **Prefect** (Apache 2.0): Production-grade workflow orchestration with retry, caching, and monitoring.
- **Just/Makefile**: Simple, proven, no new dependencies.

### 3. Phase 3 Should Be Split

**Phase 3a** (4 weeks): Audio (Whisper ASR only), Multimodal (LLaVA VLM), Optuna (for existing backends only)
**Phase 3b** (4 weeks): Classical ML (sklearn, XGBoost, LightGBM), data augmentation
**Phase 3c** (4 weeks): Pipeline runner, DVC, CatBoost, Prophet, TTS

This reduces risk by shipping incrementally and getting feedback before committing to later features.

### 4. Optuna Alternative

Consider **Ray Tune** (Apache 2.0) instead of Optuna:
- Better distributed training support
- Built-in early stopping (ASHA scheduler)
- Better integration with PyTorch/HF Trainer via `ray[tune]` + `optuna` backend
- However: heavier dependency, more complex setup

Or: Use **Weights & Biases Sweeps** (free tier) which is simpler for single-machine use.

**Recommendation**: Optuna is actually the right choice for ForgeML's scope (single-machine, lightweight). But integration should be limited to HF Trainer-based backends first, not custom training loops.

---

## What Could Break

### 1. Backend Auto-Discovery Regression

The `_discover_backends()` function iterates all modules in `forgeml/backends/`. Adding 8+ new modules increases:
- Import time (see Performance Impact)
- Risk of import-order bugs (if a new backend module accidentally imports a heavy dependency at module level)
- Risk of name collisions in the `_REGISTRY` dict

**Specific scenario**: A new backend module has a top-level `import torch` instead of a lazy import. This causes `forge --help` to take 5+ seconds.

### 2. Config Schema Breaking Changes

`ForgeConfig` uses `model_config = ConfigDict(extra="forbid")`. Any new config fields for audio/tabular must be added to the Pydantic models. This means:
- Existing config files will still validate (additive changes are safe).
- BUT: if the new config fields have required defaults, existing configs might break.
- `DatasetConfig` uses `extra="allow"` -- this is safe for adding new fields.
- `TrainingConfig` uses `extra="forbid"` -- any new fields (e.g., `sample_rate`, `n_estimators`) require explicit model changes.

**Specific scenario**: A user upgrades ForgeML from Phase 2 to Phase 3. Their existing `forge.yaml` for vision training now fails validation because a new required field was added to `ModelConfig`.

### 3. Task Registry Conflicts

The `Modality` enum already has `AUDIO` and `MULTIMODAL` defined (in `types.py`). This is forward-looking but means task registration must use these exact enum values. New modality `TABULAR` is **not** in the enum. Adding it requires modifying the `Modality` enum, which could break existing `TaskType.from_string()` parsing if not handled carefully.

### 4. Test Suite Gaps

Current test coverage is focused on:
- Unit tests for config validation, task registry, backend registry
- Mocked backend tests (no actual training)
- No integration tests that run actual training (even on tiny datasets)

Phase 3 will multiply the untested surface area. Without integration tests, regressions will be caught only by users.

### 5. `_MODALITY_PRIORITY` in Registry

The backend registry has hardcoded modality priority lists:
```python
_MODALITY_PRIORITY = {
    "text": ["unsloth", "trl", ...],
    "vision": ["vision-classification", "ultralytics", "diffusers"],
}
```
Phase 3 must add `"audio"`, `"multimodal"`, and `"tabular"` priority lists. If forgotten, `get_for_task()` will fall through to random backend ordering.

---

## Edge Cases & Failure Modes

### Audio Edge Cases

1. **Zero-length audio file**: A corrupted or empty WAV file passed to the data loader should raise a clear error, not crash.
2. **Extremely long audio** (>5 minutes): Whisper's max input is 30 seconds. Long audio must be chunked, but chunking strategy affects WER.
3. **Multi-channel audio**: Stereo/5.1 audio must be downmixed to mono. Failure to do so produces garbage features.
4. **Sample rate mismatch**: Loading a 44.1kHz file without resampling to 16kHz silently degrades Whisper performance.
5. **Non-audio files in audio directory**: A `.txt` or `.jpg` file in the audio data directory should be skipped with a warning, not crash.

### Multimodal Edge Cases

1. **Missing images**: A VLM training sample references an image that does not exist on disk. Should skip with warning, not crash.
2. **Corrupt images**: A truncated JPEG should be caught during data loading, not during training (which would crash mid-epoch).
3. **Very large images**: A 4000x4000 image should be resized during loading, not stored at full resolution in memory.
4. **Mixed image formats**: Dataset contains a mix of JPEG, PNG, WebP, BMP. All must be handled.
5. **Image URLs vs paths**: Some VLM datasets reference images by URL, not local path. The loader must handle both (or refuse URLs with a clear error).

### Classical ML Edge Cases

1. **Missing values in tabular data**: NaN handling strategy must be configurable. sklearn's `SimpleImputer` vs dropping rows vs error.
2. **Categorical features**: String columns must be encoded. Label encoding vs one-hot vs target encoding. ForgeML must decide or let the user choose.
3. **Class imbalance**: A classification dataset with 95%/5% class distribution. SMOTE? Class weights? ForgeML must provide options.
4. **Feature scaling**: Some models (SVM, KNN) require scaling; others (tree-based) do not. ForgeML must handle this per-backend.
5. **Very wide datasets**: 1000+ features. Feature selection becomes necessary.
6. **Pickle/joblib security**: Loading a pickled model can execute arbitrary code. This is a known security risk.

### Pipeline Runner Edge Cases

1. **Circular dependencies**: Step A depends on B, B depends on A. Must be detected and rejected.
2. **Step output not found**: Step B depends on Step A's output file, but Step A did not produce it. Clear error needed.
3. **Partial failure recovery**: Steps A, B complete; Step C fails; Steps D, E depend on C. Re-running should skip A, B and retry C.
4. **Concurrent modifications**: Two `forge run` processes running the same pipeline simultaneously. File locking needed.
5. **Expression injection**: The `when` conditional must not use `eval()`. A malicious config could execute arbitrary code.

### Optuna Edge Cases

1. **No improvement after N trials**: Optuna runs 50 trials and none beat the baseline. ForgeML should report this clearly.
2. **Disk exhaustion**: Each trial saves a model checkpoint. 100 trials of a 7B model = 700GB+.
3. **Trial crashes**: A trial OOMs. Optuna should mark it as failed and continue, not crash the entire search.
4. **Resuming searches**: User interrupts a 100-trial search at trial 42. Resuming should continue from trial 43, not restart.

---

## Suggested Mitigations

| Risk | Mitigation |
|---|---|
| Cleanlab scope limitations | Use Cleanlab for classification/tabular; custom validation for audio/multimodal |
| Coqui TTS abandoned | Use SpeechBrain (Apache 2.0) or defer TTS to Phase 4 |
| Scope too large | Split into Phase 3a/3b/3c (3 sub-phases of 4 weeks each) |
| Classical ML paradigm mismatch | Create `TabularBackend` base class with different interface |
| Pipeline runner complexity | Use DVC pipelines or defer to Phase 5 |
| Audio native deps on Windows | Bundle libsndfile via soundfile wheel; document ffmpeg requirement |
| Prophet C++ compilation | Provide pre-built wheel links; allow `[timeseries]` to be optional |
| Import time regression | Benchmark `forge --help` time before/after; set 500ms budget |
| Config schema breaks | Add new config fields as Optional with None defaults only |
| Optuna cross-cutting complexity | Start with HF Trainer backends only; add custom loops later |
| VLM VRAM requirements | Auto-detect VRAM and warn if insufficient; default to 4-bit |
| Pickle security | Default to ONNX export for classical ML; warn on pickle load |
| Expression injection in pipeline `when` | Use a safe expression parser (ast.literal_eval or restricted grammar) |
| Backend discovery slowdown | Cache discovery results; only re-scan on first `forge train` |

---

## Suggested Tests

### Regression Tests (MUST HAVE)

1. **`forge --help` latency**: Assert CLI help renders in <500ms after Phase 3 changes.
2. **Existing config validation**: All sample configs in `configs/samples/` and `configs/templates/` still validate after schema changes.
3. **Backend auto-discovery**: All Phase 1+2 backends still register correctly after Phase 3 modules are added.
4. **Task registry**: Phase 1+2 tasks still resolve to correct backends.
5. **Import isolation**: `import forgeml` does not import torch, sklearn, librosa, etc. (lazy loading enforcement).

### Audio Tests

6. **Audio data loader**: Load a tiny WAV file, verify sample rate, channels, and feature extraction.
7. **Audio format rejection**: Attempt to load a non-audio file; assert clear error.
8. **Sample rate resampling**: Load 44.1kHz audio; verify it is resampled to 16kHz.
9. **Whisper backend registration**: Verify the backend registers and reports correct `supported_tasks`.

### Multimodal Tests

10. **VLM data loader**: Load a tiny image + text pair; verify correct tokenization with image tokens.
11. **Missing image handling**: VLM dataset references non-existent image; assert clear error.
12. **Image format support**: Load JPEG, PNG, WebP images; verify all work.

### Classical ML Tests

13. **sklearn backend registration**: Verify registration and `supported_tasks`.
14. **Tabular data loading**: Load a CSV; verify columns, dtypes, missing value handling.
15. **ONNX export for sklearn**: Train a simple model; export to ONNX; verify loadable.
16. **Config validation**: Verify that tabular configs validate without requiring DL-specific fields.

### Pipeline Runner Tests

17. **DAG validation**: Assert circular dependency detection.
18. **Step execution order**: Verify topological sort produces correct execution order.
19. **Expression safety**: Assert that `when` conditions cannot execute arbitrary code.
20. **Partial re-run**: Simulate step failure; verify re-run skips completed steps.

### Cross-Cutting Tests

21. **Optuna integration**: Run 2 trials of a mocked backend; verify best trial is selected.
22. **DVC initialization**: Verify DVC init does not corrupt existing git repo.
23. **Memory limit**: Load a large audio dataset; verify memory stays within bounds.

---

## Priority Ranking (Likelihood x Impact)

| Rank | Risk | Likelihood | Impact | Score |
|---|---|---|---|---|
| 1 | Scope too large, Phase 3 ships late/incomplete | Very High | High | **CRITICAL** |
| 2 | Classical ML paradigm mismatch forces bad abstractions | High | High | **HIGH** |
| 3 | Pipeline runner becomes a maintenance black hole | High | High | **HIGH** |
| 4 | Coqui TTS abandoned, breaks on newer Python/torch | High | Medium | **HIGH** |
| 5 | Audio native deps fail on Windows | Medium | High | **HIGH** |
| 6 | Optuna integration across custom training loops is fragile | Medium | High | **HIGH** |
| 7 | VLM VRAM requirements exclude most users | Medium | Medium | **MODERATE** |
| 8 | Import time regression (>1s for `forge --help`) | Medium | Medium | **MODERATE** |
| 9 | Prophet fails to install on Windows/macOS ARM | Medium | Medium | **MODERATE** |
| 10 | Config schema changes break existing user configs | Low | High | **MODERATE** |
| 11 | Backend auto-discovery regression | Low | High | **MODERATE** |
| 12 | Dependency conflicts (numpy 2.0, torch versions) | Medium | Medium | **MODERATE** |
| 13 | DVC adds unwanted complexity for simple users | Low | Medium | **LOW** |
| 14 | Expression injection in pipeline `when` condition | Low | Very High | **LOW** (but must be addressed) |

---

## Final Recommendation

**Phase 3 should be split into at least two sub-phases.**

**Phase 3a (Core New Modalities):**
- Whisper ASR finetuning (audio/asr) -- clear value, well-understood
- LLaVA/VLM finetuning (multimodal/vlm) -- high demand, extends existing patterns
- Optuna for HF Trainer backends only -- cross-cutting but limited scope
- Data augmentation (Albumentations for vision, audiomentations for audio)

**Phase 3b (Classical ML + Infrastructure):**
- sklearn, XGBoost, LightGBM, CatBoost -- different paradigm, needs separate design
- Prophet time series -- platform-sensitive, needs testing
- DVC data versioning -- infrastructure concern
- Pipeline runner (`forge run`) -- or use DVC pipelines instead
- VLMEvalKit evaluation

**Defer to Phase 4:**
- Coqui TTS (or replace with SpeechBrain)

This approach:
1. Reduces Phase 3a scope to something achievable in 4 weeks
2. Gives time to design the tabular/classical ML interface properly
3. Avoids the MPL licensing risk (Coqui)
4. Allows audio/multimodal to ship and get user feedback before committing to classical ML
5. Cleanlab (Apache-2.0) is included in Phase 3c for data validation
