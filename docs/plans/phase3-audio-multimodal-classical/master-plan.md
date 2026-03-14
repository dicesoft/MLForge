# ForgeML Phase 3 — Master Implementation Plan

## Audio, Multimodal, Classical ML & Cross-Cutting Infrastructure

---

## 1. Context

### 1.1 Feature Description

Phase 3 extends ForgeML beyond text and vision into three new modalities (audio, multimodal, classical ML), adds cross-cutting infrastructure (hyperparameter search, data augmentation, data versioning, pipeline runner), and expands evaluation capabilities.

### 1.2 Goals

1. Enable audio model training: Whisper ASR finetuning, TTS, audio classification
2. Enable multimodal VLM finetuning with GGUF vision export
3. Enable classical ML training: sklearn, XGBoost, LightGBM, CatBoost, Prophet
4. Integrate Optuna hyperparameter search across backends
5. Add data quality, augmentation, and versioning tools
6. Provide a pipeline runner for multi-step ML workflows

### 1.3 Scope Decision: Sub-Phase Split

**Based on the devil's advocate analysis, Phase 3 is split into sub-phases to manage risk:**

| Sub-Phase | Focus | Estimated Effort |
|-----------|-------|------------------|
| **Phase 3a** | Audio (ASR) + Multimodal (VLM) + Augmentation | 4 weeks |
| **Phase 3b** | Classical ML + Tabular + Evaluation | 4 weeks |
| **Phase 3c** | Optuna + Pipeline Runner + DVC | 3 weeks |
| **Deferred** | Coqui TTS (abandoned library) | Phase 4+ |

### 1.4 Key Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Split Phase 3 into sub-phases | 3a → 3b → 3c | Scope is 2-3x Phase 2; incremental delivery reduces risk |
| Include Cleanlab | Use as optional dep for data validation | Apache-2.0 is compatible with MIT license |
| Defer Coqui TTS | Replace with SpeechBrain or defer | Coqui AI shut down 2023; library effectively abandoned |
| CLI naming: `forge train ml` | `ml` CLI, `tabular` config modality | Mirrors `llm` CLI / `text` config pattern |
| Optuna integration | Config-driven, wrapper pattern | No new CLI command; `search:` section in YAML triggers it |
| Pipeline runner | Simple DAG with safe expression eval | Avoid building a full workflow engine; no `eval()` |
| Config changes | All optional fields with `None` defaults | Zero breaking changes to existing configs |

---

## 2. Phase 3a — Audio + Multimodal (Weeks 1–4)

### 2.1 Tasks

| # | Task | Files | Complexity | Depends On |
|---|------|-------|------------|------------|
| 1 | Add `TABULAR` to `Modality` enum and modality aliases | `tasks/types.py` | S | — |
| 2 | Create `AudioBackend` ABC in base.py | `backends/base.py` | S | — |
| 3 | Create `MultimodalBackend` ABC in base.py | `backends/base.py` | S | — |
| 4 | Add audio task registrations (`audio.py`) | `tasks/audio.py` | S | 1 |
| 5 | Add multimodal task registrations (`multimodal.py`) | `tasks/multimodal.py` | S | 1 |
| 6 | Add `AudioConfig`, `MultimodalConfig`, `AugmentationConfig` to Pydantic models | `config/models.py` | M | — |
| 7 | Extend `ForgeConfig` with optional `audio`, `multimodal`, `augmentation` fields | `config/models.py` | S | 6 |
| 8 | Add audio/multimodal task defaults to `defaults.py` | `config/defaults.py` | S | 4, 5 |
| 9 | Add `audio`, `multimodal` to `_MODALITY_PRIORITY` and `_hints` in registry | `backends/registry.py` | S | 4, 5 |
| 10 | Create `AudioLoader` for audio datasets | `data/audio_loader.py` | L | — |
| 11 | Create `MultimodalLoader` for VLM datasets | `data/multimodal_loader.py` | L | — |
| 12 | Implement `WhisperBackend` (audio/asr) | `backends/whisper.py` | XL | 2, 10 |
| 13 | Implement `AudioClassificationBackend` | `backends/audio_classification.py` | L | 2, 10 |
| 14 | Implement `LLaVABackend` (multimodal/vlm) | `backends/llava.py` | XL | 3, 11 |
| 15 | Add `forge train audio` CLI command | `cli/train.py` | M | 12, 13 |
| 16 | Add `forge train multimodal` CLI command | `cli/train.py` | M | 14 |
| 17 | Add `forge eval audio` CLI command (WER/CER) | `cli/eval.py` | M | 12 |
| 18 | Add `forge convert gguf-vision` CLI command | `cli/convert.py` | M | 14 |
| 19 | Create audio init templates (audio-asr, audio-classification) | `configs/templates/`, `cli/init_cmd.py` | M | 8 |
| 20 | Create multimodal init template (multimodal-vlm) | `configs/templates/`, `cli/init_cmd.py` | S | 8 |
| 21 | Add `show_audio_next_steps()`, `show_multimodal_next_steps()` helpers | `cli/_helpers.py` | S | 15, 16 |
| 22 | Modality-aware training summary (hide LoRA/GPU for audio when N/A) | `cli/_helpers.py` | M | 15 |
| 23 | Add data augmentation module (Albumentations + audiomentations) | `data/augmentation.py` | L | — |
| 24 | Add `forge data augment` CLI command | `cli/data.py` | M | 23 |
| 25 | New exception types: `AudioError`, `DataPipelineError` | `exceptions.py` | S | — |
| 26 | Add `audio`, `multimodal` extras to `pyproject.toml` | `pyproject.toml` | S | — |
| 27 | Sample configs: `whisper-arabic.yaml`, `llava-vlm.yaml` | `configs/samples/` | S | 12, 14 |
| 28 | Unit tests: audio loader, config validation, task registry | `tests/` | L | 10, 6, 4 |
| 29 | Unit tests: multimodal loader, LLaVA backend mock | `tests/` | L | 11, 14 |
| 30 | Regression tests: existing configs still validate, backend discovery | `tests/` | M | 7, 9 |

### 2.2 Acceptance Criteria

- `forge train audio --config whisper.yaml` trains a Whisper model (mocked in tests)
- `forge train multimodal --config llava.yaml` trains a VLM (mocked in tests)
- `forge eval audio --model ./output --metric wer` evaluates WER
- `forge convert gguf-vision --model ./output` produces model.gguf + mmproj.gguf
- `forge init my-asr --template audio/asr` creates valid project
- All Phase 1+2 configs and backends unaffected (regression tests pass)
- `forge --help` renders in <500ms

---

## 3. Phase 3b — Classical ML + Tabular (Weeks 5–8)

### 3.1 Tasks

| # | Task | Files | Complexity | Depends On |
|---|------|-------|------------|------------|
| 31 | Create `TabularBackend` ABC in base.py | `backends/base.py` | S | — |
| 32 | Add tabular task registrations (`tabular.py`) | `tasks/tabular.py` | S | Phase 3a #1 |
| 33 | Add `TabularConfig` Pydantic model | `config/models.py` | M | — |
| 34 | Extend `ForgeConfig` with optional `tabular` field | `config/models.py` | S | 33 |
| 35 | Add tabular task defaults to `defaults.py` | `config/defaults.py` | S | 32 |
| 36 | Add `tabular` to `_MODALITY_PRIORITY` and `_hints` in registry | `backends/registry.py` | S | 32 |
| 37 | Create `TabularLoader` for CSV/Parquet/tabular data | `data/tabular_loader.py` | L | — |
| 38 | Implement `SklearnBackend` (classification, regression, clustering, anomaly) | `backends/sklearn_backend.py` | XL | 31, 37 |
| 39 | Implement `XGBoostBackend` | `backends/xgboost_backend.py` | L | 31, 37 |
| 40 | Implement `LightGBMBackend` | `backends/lightgbm_backend.py` | L | 31, 37 |
| 41 | Implement `CatBoostBackend` | `backends/catboost_backend.py` | L | 31, 37 |
| 42 | Implement `ProphetBackend` (time series) | `backends/prophet_backend.py` | L | 31, 37 |
| 43 | Add `forge train ml` CLI command (no --tensorboard-auto, no GPU detection) | `cli/train.py` | M | 38-42 |
| 44 | Add `forge eval ml` CLI command (accuracy, F1, AUC, RMSE, confusion matrix) | `cli/eval.py` | M | 38 |
| 45 | Add `show_ml_next_steps()` helper | `cli/_helpers.py` | S | 43 |
| 46 | Modality-aware training summary (skip GPU/LoRA for tabular) | `cli/_helpers.py` | M | 43 |
| 47 | Create tabular init templates (tabular-classification, tabular-regression, tabular-time-series) | `configs/templates/`, `cli/init_cmd.py` | M | 35 |
| 48 | ONNX export for sklearn models (via skl2onnx) | `export/` | M | 38 |
| 49 | ONNX export for XGBoost/LightGBM/CatBoost | `export/` | M | 39-41 |
| 50 | Add `tabular`, `timeseries` extras to `pyproject.toml` | `pyproject.toml` | S | — |
| 51 | Sample configs: `xgboost-classification.yaml`, `prophet-timeseries.yaml` | `configs/samples/` | S | 39, 42 |
| 52 | Add VLMEvalKit integration for multimodal evaluation | `evaluation/vlm_eval.py` | L | Phase 3a #14 |
| 53 | Add classical ML evaluation module (metrics, confusion matrix, CV scores) | `evaluation/ml_eval.py` | M | 38 |
| 54 | Unit tests: tabular loader, all backends, config validation | `tests/` | L | 37-42 |
| 55 | Unit tests: ONNX export, ML eval module | `tests/` | M | 48-49, 53 |
| 56 | Regression tests: no startup latency regression | `tests/` | S | 36 |

### 3.2 Acceptance Criteria

- `forge train ml --config xgboost.yaml` trains an XGBoost model
- `forge eval ml --model ./output --data test.csv` shows metrics + confusion matrix
- `forge convert onnx --model ./output` exports sklearn/XGBoost to ONNX
- `forge init my-clf --template tabular/classification` creates valid project
- `forge train ml` does NOT show GPU/CUDA/LoRA info
- `forge --help` still renders in <500ms with all new backends

---

## 4. Phase 3c — Cross-Cutting Infrastructure (Weeks 9–11)

### 4.1 Tasks

| # | Task | Files | Complexity | Depends On |
|---|------|-------|------------|------------|
| 57 | Add `OptunaConfig` Pydantic model | `config/models.py` | S | — |
| 58 | Extend `ForgeConfig` with optional `optuna` field | `config/models.py` | S | 57 |
| 59 | Create `OptunaSearchRunner` wrapper (wraps any backend.train()) | `search/optuna_runner.py` | XL | 57 |
| 60 | Integrate Optuna with HF Trainer-based backends (trl, whisper, vision) | `search/optuna_runner.py` | L | 59 |
| 61 | Detect `optuna:` in config and switch to search mode in train commands | `cli/train.py` | M | 59 |
| 62 | Add `SearchError` exception type | `exceptions.py` | S | — |
| 63 | Create `PipelineConfig` model (DAG steps, dependencies, conditions) | `config/pipeline.py` | M | — |
| 64 | Implement DAG engine with topological sort (Kahn's algorithm) | `pipeline/engine.py` | XL | 63 |
| 65 | Implement safe expression evaluator for `when` conditions (no `eval()`) | `pipeline/expressions.py` | M | — |
| 66 | Implement step execution with subprocess (forge commands, no shell=True) | `pipeline/executor.py` | L | 64 |
| 67 | Implement state tracking for resume/re-run | `pipeline/state.py` | M | 64 |
| 68 | Add `forge run` CLI command (with --dry-run, --resume, --step) | `cli/run.py` | M | 64-67 |
| 69 | Add `PipelineError` exception type | `exceptions.py` | S | — |
| 70 | DVC thin wrapper: `forge data version` command | `cli/data.py`, `data/versioning.py` | M | — |
| 71 | Cleanlab data validation integration: label issues, duplicates, outliers | `data/cleanlab_validation.py` | M | — |
| 72 | Add `forge data validate` CLI command (Cleanlab-powered) | `cli/data.py` | M | 71 |
| 73 | Text augmentation via nlpaug | `data/augmentation.py` | M | Phase 3a #23 |
| 74 | Add `optuna`, `dvc`, `pipeline` extras to `pyproject.toml` | `pyproject.toml` | S | — |
| 75 | Sample pipeline config: `full-llm-pipeline.yaml` | `configs/samples/` | S | 64 |
| 76 | Unit tests: Optuna runner, pipeline DAG, expression evaluator, state management | `tests/` | XL | 59-67 |
| 77 | Integration tests: pipeline dry-run, circular dependency detection | `tests/` | M | 64 |
| 78 | Security test: expression evaluator does not allow code injection | `tests/` | S | 65 |

### 4.2 Acceptance Criteria

- `forge train llm --config forge.yaml` with `optuna:` section runs N trials
- `forge run pipeline.yaml --dry-run` shows DAG execution plan
- `forge run pipeline.yaml` executes steps in dependency order
- `forge run pipeline.yaml --resume` skips completed steps
- `forge data version "snapshot v1"` creates DVC checkpoint
- `forge data validate --config forge.yaml` shows data quality report
- Pipeline `when` conditions cannot execute arbitrary code (security test passes)

---

## 5. Dependencies Between Phases

```
Phase 3a (Audio + Multimodal + Augmentation)
    │
    ├──► Phase 3b (Classical ML + Tabular + VLMEval)
    │        │
    │        └──► Phase 3c (Optuna + Pipeline + DVC)
    │
    └──► Phase 3c (Optuna references existing backends)
```

**Critical path:** Phase 3a must complete before 3b/3c because:
- `TABULAR` enum added in 3a is needed by 3b
- Modality-aware CLI patterns established in 3a are replicated in 3b
- Optuna integration (3c) wraps backends from 3a and 3b

---

## 6. Test Plan

### 6.1 Regression Tests (All Phases)

| Test | Description | Priority |
|------|-------------|----------|
| `test_existing_configs_still_validate` | All Phase 1+2 sample/template configs validate | P0 |
| `test_backend_autodiscovery_unchanged` | Phase 1+2 backends still register and resolve | P0 |
| `test_forge_help_latency` | `forge --help` renders in <500ms | P0 |
| `test_lazy_import_enforcement` | `import forgeml` does not import torch/sklearn/librosa | P0 |
| `test_existing_task_resolution` | text/chat → unsloth, vision/classification → vision-classification | P0 |

### 6.2 Audio Tests (Phase 3a)

| Test | Description | Priority |
|------|-------------|----------|
| `test_audio_config_validation` | audio/asr config passes Pydantic validation | P0 |
| `test_audio_loader_resampling` | 44.1kHz → 16kHz resampling works | P0 |
| `test_audio_loader_duration_filter` | Samples outside duration bounds are filtered | P1 |
| `test_audio_loader_corrupt_file` | Corrupt audio file produces clear error | P1 |
| `test_whisper_backend_registration` | Whisper registers for audio/asr | P0 |
| `test_train_audio_rejects_text_task` | `forge train audio` with text/chat config → exit code 2 | P0 |
| `test_wer_evaluation` | WER calculation on sample data | P1 |

### 6.3 Multimodal Tests (Phase 3a)

| Test | Description | Priority |
|------|-------------|----------|
| `test_multimodal_config_validation` | multimodal/vlm config passes validation | P0 |
| `test_vlm_data_loader_mixed_inputs` | Image + text pairs load correctly | P0 |
| `test_missing_image_handling` | Missing image reference → clear error | P1 |
| `test_llava_backend_registration` | LLaVA registers for multimodal/vlm | P0 |
| `test_gguf_vision_export_produces_two_files` | Export creates model.gguf + mmproj.gguf | P1 |

### 6.4 Classical ML Tests (Phase 3b)

| Test | Description | Priority |
|------|-------------|----------|
| `test_tabular_config_no_lora` | Tabular defaults have lora.enabled=False | P0 |
| `test_tabular_config_rejects_lora_enabled` | tabular + lora.enabled=True → warning/error | P1 |
| `test_tabular_loader_csv` | Load CSV, split features/target correctly | P0 |
| `test_tabular_loader_missing_values` | NaN handling strategy works | P1 |
| `test_sklearn_backend_classification` | Mock sklearn train + predict | P0 |
| `test_xgboost_backend_regression` | Mock XGBoost train + metrics | P0 |
| `test_prophet_backend_timeseries` | Mock Prophet train + forecast | P1 |
| `test_train_ml_no_gpu_detection` | `forge train ml` output has no CUDA/VRAM | P0 |
| `test_onnx_export_sklearn` | sklearn → ONNX export works | P1 |
| `test_classical_ml_evaluation` | Accuracy, F1, AUC metrics computed correctly | P0 |

### 6.5 Cross-Cutting Tests (Phase 3c)

| Test | Description | Priority |
|------|-------------|----------|
| `test_optuna_config_validation` | OptunaConfig validates search space | P0 |
| `test_optuna_runner_2_trials` | Mocked backend, 2 trials, best selected | P0 |
| `test_optuna_trial_failure_handled` | OOM trial marked failed, search continues | P1 |
| `test_pipeline_dag_topological_sort` | Correct execution order | P0 |
| `test_pipeline_circular_dependency` | Circular dep detected and rejected | P0 |
| `test_pipeline_dry_run` | --dry-run shows plan, no execution | P0 |
| `test_pipeline_resume` | Completed steps skipped on resume | P1 |
| `test_expression_evaluator_safety` | No code injection via `when` conditions | P0 |
| `test_dvc_init_preserves_git` | DVC init doesn't corrupt existing git repo | P1 |

---

## 7. Risk Register

### 7.1 Critical Risks

| # | Risk | Likelihood | Impact | Mitigation |
|---|------|------------|--------|------------|
| R1 | Scope too large — Phase 3 ships late/incomplete | Very High | High | **Split into 3a/3b/3c sub-phases; ship incrementally** |
| R2 | Classical ML paradigm mismatch forces bad abstractions | High | High | **Separate `TabularBackend` ABC with different interface; `hyperparams: dict` passthrough** |

### 7.2 High Risks

| # | Risk | Likelihood | Impact | Mitigation |
|---|------|------------|--------|------------|
| R3 | Pipeline runner becomes maintenance black hole | High | High | **Keep simple: no parallelism, no retries (v1); use safe expr parser** |
| R4 | Coqui TTS abandoned, breaks on newer Python/torch | High | Medium | **Defer TTS; consider SpeechBrain (Apache 2.0) for Phase 4** |
| R5 | Audio native deps fail on Windows | Medium | High | **Use soundfile (bundles libsndfile on Windows); document ffmpeg requirement** |
| R6 | Optuna integration across custom training loops is fragile | Medium | High | **Limit to HF Trainer backends first; custom loops in Phase 4** |

### 7.3 Moderate Risks

| # | Risk | Likelihood | Impact | Mitigation |
|---|------|------------|--------|------------|
| R7 | VLM VRAM requirements exclude most users | Medium | Medium | **Auto-detect VRAM and warn; default 4-bit quantization** |
| R8 | Import time regression (>1s for `forge --help`) | Medium | Medium | **Benchmark before/after; 500ms budget; cache backend discovery** |
| R9 | Prophet fails to install on Windows/macOS ARM | Medium | Medium | **Isolate in `[timeseries]` extra; document MSVC requirement** |
| R10 | Config schema changes break existing configs | Low | High | **All new fields Optional with None defaults; regression test suite** |
| R11 | Dependency conflicts (numpy 2.0, torch versions) | Medium | Medium | **Strict optional isolation; test matrix with CI** |
| R12 | Expression injection in pipeline `when` condition | Low | Very High | **Use `ast.literal_eval` or restricted grammar; never `eval()`** |

---

## 8. File Structure

### 8.1 New Files (Phase 3a)

```
src/forgeml/
├── backends/
│   ├── whisper.py                    # WhisperBackend (audio/asr)
│   ├── audio_classification.py       # AudioClassificationBackend
│   └── llava.py                      # LLaVABackend (multimodal/vlm)
├── data/
│   ├── audio_loader.py               # Audio dataset loading + resampling
│   ├── multimodal_loader.py          # VLM mixed-input data loading
│   └── augmentation.py               # Cross-modality augmentation
├── tasks/
│   ├── audio.py                      # Audio task registrations
│   └── multimodal.py                 # Multimodal task registrations
├── evaluation/
│   └── audio_eval.py                 # WER/CER evaluation
configs/
├── templates/
│   ├── audio-asr.yaml
│   ├── audio-classification.yaml
│   └── multimodal-vlm.yaml
├── samples/
│   ├── whisper-arabic.yaml
│   └── llava-vlm.yaml
```

### 8.2 New Files (Phase 3b)

```
src/forgeml/
├── backends/
│   ├── sklearn_backend.py            # SklearnBackend
│   ├── xgboost_backend.py            # XGBoostBackend
│   ├── lightgbm_backend.py           # LightGBMBackend
│   ├── catboost_backend.py           # CatBoostBackend
│   └── prophet_backend.py            # ProphetBackend (time series)
├── data/
│   └── tabular_loader.py             # CSV/Parquet tabular data loading
├── tasks/
│   └── tabular.py                    # Tabular task registrations
├── evaluation/
│   ├── ml_eval.py                    # Classical ML metrics + confusion matrix
│   └── vlm_eval.py                   # VLMEvalKit integration
configs/
├── templates/
│   ├── tabular-classification.yaml
│   ├── tabular-regression.yaml
│   └── tabular-time-series.yaml
├── samples/
│   ├── xgboost-classification.yaml
│   └── prophet-timeseries.yaml
```

### 8.3 New Files (Phase 3c)

```
src/forgeml/
├── search/
│   ├── __init__.py
│   └── optuna_runner.py              # Optuna wrapper for any backend
├── pipeline/
│   ├── __init__.py
│   ├── engine.py                     # DAG engine with topological sort
│   ├── expressions.py                # Safe expression evaluator
│   ├── executor.py                   # Step execution via subprocess
│   └── state.py                      # Pipeline state tracking for resume
├── data/
│   ├── versioning.py                 # DVC thin wrapper
│   └── cleanlab_validation.py        # Cleanlab data quality validation
├── cli/
│   └── run.py                        # `forge run` command
configs/
├── samples/
│   └── full-llm-pipeline.yaml
```

### 8.4 Modified Files (All Phases)

```
src/forgeml/
├── backends/base.py                  # + AudioBackend, MultimodalBackend, TabularBackend ABCs
├── backends/registry.py              # + audio/multimodal/tabular priority + hints
├── config/models.py                  # + AudioConfig, MultimodalConfig, TabularConfig, OptunaConfig, AugmentationConfig
├── config/defaults.py                # + Task defaults for all new task types
├── tasks/types.py                    # + TABULAR Modality, modality aliases
├── tasks/__init__.py                 # + import audio, multimodal, tabular modules
├── cli/app.py                        # + register run_app
├── cli/train.py                      # + train_audio, train_multimodal, train_ml commands
├── cli/eval.py                       # + eval_audio, eval_ml commands
├── cli/data.py                       # + data augment, validate, version commands
├── cli/convert.py                    # + convert gguf-vision command
├── cli/init_cmd.py                   # + VALID_TEMPLATES, template maps, prompt functions
├── cli/_helpers.py                   # + modality-aware summary, next steps helpers
├── exceptions.py                     # + AudioError, PipelineError, DataPipelineError, SearchError
├── data/__init__.py                  # + exports for new loaders
pyproject.toml                        # + audio, multimodal, tabular, timeseries, optuna, dvc extras
```

---

## 9. Dependency Management

### 9.1 New `pyproject.toml` Extras

```toml
[project.optional-dependencies]
# Phase 3a
audio = ["librosa>=0.10", "soundfile>=0.12", "torchaudio", "audiomentations>=0.36"]
multimodal = ["Pillow>=10.0", "peft>=0.7"]

# Phase 3b
tabular = ["scikit-learn>=1.4", "pandas>=2.0"]
xgboost = ["xgboost>=2.0", "scikit-learn>=1.4", "pandas>=2.0"]
lightgbm = ["lightgbm>=4.0", "scikit-learn>=1.4", "pandas>=2.0"]
catboost = ["catboost>=1.2", "scikit-learn>=1.4", "pandas>=2.0"]
timeseries = ["prophet>=1.1", "pandas>=2.0"]
ml = ["scikit-learn>=1.4", "xgboost>=2.0", "lightgbm>=4.0", "pandas>=2.0"]

# Phase 3c
optuna = ["optuna>=3.5"]
dvc = ["dvc>=3.0"]
data-quality = ["cleanlab>=2.6", "pandas>=2.0"]
augmentation = ["albumentations>=1.4", "audiomentations>=0.36", "nlpaug>=1.1"]
```

### 9.2 Lazy Import Requirements

All of the following must be lazy-loaded (never at module top level):
`torchaudio`, `librosa`, `soundfile`, `audiomentations`, `sklearn`, `xgboost`, `lightgbm`, `catboost`, `prophet`, `optuna`, `dvc`, `cleanlab`, `albumentations`, `nlpaug`, `vlmeval`

---

## 10. References

### 10.1 Analysis Documents

- [UX Analysis](./ux-analysis.md) — CLI patterns, config UX, templates, error handling, progressive disclosure
- [Technical Architecture](./tech-architecture.md) — Backend ABCs, data loaders, config schemas, integration points
- [Devil's Advocate Review](./devils-advocate.md) — Risks, licensing, edge cases, alternatives, mitigations

### 10.2 Key Source Files

| File | Relevance |
|------|-----------|
| `src/forgeml/backends/base.py` | Backend ABC pattern to extend |
| `src/forgeml/backends/registry.py` | Auto-discovery, modality priority, install hints |
| `src/forgeml/tasks/types.py` | Modality enum, TaskType, task resolution |
| `src/forgeml/config/models.py` | Pydantic config models to extend |
| `src/forgeml/config/defaults.py` | Per-task defaults to extend |
| `src/forgeml/cli/train.py` | Training command pattern to replicate |
| `src/forgeml/cli/init_cmd.py` | Template system, interactive prompts |
| `src/forgeml/cli/_helpers.py` | Training summary, next steps helpers |
| `src/forgeml/data/loader.py` | Data loading pattern to follow |
| `src/forgeml/data/vision_loader.py` | Vision loader pattern (reference for audio/multimodal) |
| `docs/ForgeML-Design-v2.md` | Design document sections 7.5, 7.4, 7.10, 8, 9 |

### 10.3 Design Document References

- Section 2.1: Task Type Taxonomy (audio/*, multimodal/*, tabular/*)
- Section 5.3: Audio backend comparison (Whisper vs SpeechBrain vs Coqui)
- Section 5.4: Multimodal backend comparison (LLaVA vs InternVL vs Qwen-VL)
- Section 5.5: Classical ML backend comparison (sklearn vs XGBoost vs LightGBM)
- Section 7.5: Whisper config example
- Section 7.4: VLM (LLaVA) config example
- Section 7.10: Time Series (Prophet) config example
- Section 8: Hardware recommendations by task type
- Section 9: Backend abstraction interface (AudioBackend, MultimodalBackend, TabularBackend)
- Section 11: Phase 3 roadmap
