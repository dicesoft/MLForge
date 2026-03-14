# Phase 4 — Devil's Advocate Review

## Executive Summary

Phase 4 proposes **15 major features** simultaneously. This is the riskiest phase yet -- it nearly doubles the backend count, introduces 3 entirely new subsystems (TUI, plugins, docs site), and adds serving infrastructure that shifts ForgeML from a training tool toward a platform. **Not all of this should ship together.**

After a thorough code audit of the 26,600-line source across 92 Python files, I've identified systemic risks that Phase 4 will amplify. The current codebase already has concerning complexity hotspots (predict.py at 1,702 lines, train.py at 1,609 lines, vision_loader.py at 1,512 lines) and a test ratio of only 0.47x (12,636 test lines vs 26,601 source lines). Adding 8 new backends would push the total past 30 while the test foundation remains inadequate.

---

## Part 1: Codebase Audit Findings

Before evaluating Phase 4 proposals, the current state must be understood. These findings are based on reading actual source files, not assumptions.

### 1.1 Complexity Hotspots (Files Over 500 Lines)

| File | Lines | Classes | Functions | Concern |
|------|-------|---------|-----------|---------|
| `cli/predict.py` | 1,702 | 1 | 29 | God module. 5 predict commands sharing utilities. |
| `cli/train.py` | 1,609 | 0 | 8 | 5 training subcommands in one file. Each 200-300 lines. |
| `data/vision_loader.py` | 1,512 | 4 | 21 | ImageFolder, COCO, YOLO, HF Hub -- 4 format loaders in one file. |
| `cli/init_cmd.py` | 1,024 | 0 | 17 | Template generation with inline YAML strings. |
| `backends/trl_rl.py` | 793 | 3 | 22 | PPO/KTO/ORPO backends all in one file. |
| `backends/trl.py` | 743 | 2 | 16 | SFT + DPO backends together. |
| `config/models.py` | 562 | 18 | 37 | 18 Pydantic models in a single file. |

**Impact on Phase 4**: Adding NER/summarization/translation/QA tasks will push `train.py` and `predict.py` even further. New backends will grow the backends directory. Without refactoring first, Phase 4 accelerates the complexity spiral.

### 1.2 Test Coverage Gaps

**Source-to-test ratio**: 26,601 source LOC vs 12,636 test LOC = **0.47x coverage ratio**. For a project with 15+ backends handling GPU training, this is dangerously low.

**Modules with NO dedicated test files**:
- `cli/chat.py` (209 lines) -- no `test_chat.py`
- `cli/convert.py` (410 lines) -- no `test_convert.py`
- `cli/data.py` (530 lines) -- no `test_data_cli.py`
- `cli/eval.py` (522 lines) -- no `test_eval_cli.py`
- `cli/serve.py` (206 lines) -- only generic `test_serving.py`
- `config/defaults.py` (327 lines) -- no `test_defaults.py`
- `config/loader.py` -- only partially covered in `test_config.py`
- `data/cleanlab_validation.py` (170 lines) -- no dedicated tests
- `data/versioning.py` (155 lines) -- no dedicated tests
- `evaluation/audio_eval.py` -- no `test_audio_eval.py`
- `evaluation/vlm_eval.py` -- no `test_vlm_eval.py`
- `evaluation/ml_eval.py` -- no `test_ml_eval.py`
- `export/ml_onnx_export.py` (299 lines) -- `test_ml_export.py` exists but coverage unclear
- `pipeline/engine.py` -- only integration-level tests
- `pipeline/executor.py` -- only integration-level tests
- `search/optuna_runner.py` (389 lines) -- no `test_optuna.py`
- `publishing/hub.py` -- covered only lightly in `test_publishing.py`
- `publishing/model_card.py` (222 lines) -- no `test_model_card.py`
- `monitoring/hardware.py` (226 lines) -- `test_hw_monitor.py` exists but limited
- `venv/manager.py` (340 lines) -- `test_venv.py` exists

**Critical finding**: Most backend tests use `MagicMock` for everything -- they don't test actual config translation logic. For example, `test_backends.py` only tests `TrainResult` and `DefaultTrainingCallback`, not any backend's `train()` or `check_requirements()` logic.

### 1.3 Architectural Fragility

#### 1.3.1 The `extra="forbid"` Trap

`config/models.py` uses `extra="forbid"` on **all 18 Pydantic models** except `DatasetConfig` (which uses `extra="allow"`). This means:

- Adding any new field to YAML that doesn't match a model field **raises a validation error**
- Backend-specific config fields (e.g., Axolotl's `flash_attention`, torchtune's `recipe`) cannot be passed through
- `ModelConfig` already has backend-specific fields (`vae` for diffusers, `freeze_vision` for VLMs, `num_labels` for classification, `classifier_dropout`) -- these are hacks around `extra="forbid"`

**Risk for Phase 4**: Every new backend needs its own config fields. The current approach of adding optional fields to shared models doesn't scale. With 8 more backends, `ModelConfig` and `TrainingConfig` become grab-bags of unrelated fields.

#### 1.3.2 Hardcoded Backend Fallback Set

`config/models.py:490-525` has a hardcoded fallback set of backend names for validation:

```python
return {
    "unsloth", "trl", "trl-dpo", "trl-ppo", "trl-kto", "trl-orpo",
    "sentence-transformers", "vision-classification", "ultralytics",
    "diffusers", "whisper", "audio-classification", "llava",
    "sklearn", "xgboost", "lightgbm", "catboost", "prophet",
}
```

Every new backend must be added here AND in the registry. Forgetting either causes confusing errors. This pattern is fragile and will cause bugs as Phase 4 adds backends.

#### 1.3.3 Auto-Discovery Fragility

`registry.py:194-264` auto-discovers backends via `pkgutil.iter_modules()`. If a backend module fails to import (even silently), it's skipped with only a `debug` log. Users get "Unknown backend" errors with no indication that the backend exists but failed to load.

#### 1.3.4 God Modules in CLI

`predict.py` (1,702 lines, 29 functions) handles vision, audio, ML, multimodal, and LLM prediction in a single file. `train.py` (1,609 lines) similarly handles all 5 modalities. Adding NER/summarization/translation/QA adds ~4 more code paths to each.

---

## Part 2: Risk Register

### CRITICAL -- Severity: High, Likelihood: High

#### R1. Dependency Hell -- Backend Conflict Matrix

**Risk**: Axolotl, torchtune, and LLaMA-Factory each have overlapping but incompatible dependency trees. All three depend on `transformers`, `torch`, `peft`, and `accelerate` but may pin different versions.

**Evidence from `pyproject.toml`**:
- ForgeML already has **14 optional dependency groups** across lines 22-153
- `unsloth` extra pins `trl>=0.8` -- Axolotl may require different TRL versions
- `transformers>=4.40` is used everywhere -- Axolotl pins `transformers>=4.42,<4.46` in some releases
- torchtune requires specific PyTorch builds for certain features
- LLaMA-Factory has its own `llmtuner` package with pinned deps

**Impact**: Users who install multiple backends get `pip` resolution failures. CI breaks from version drift.

**Mitigation**:
1. Do NOT add all three simultaneously. Start with **torchtune** only (BSD-3, cleanest API, Meta-maintained)
2. Test each backend in isolated venvs in CI
3. Add `forge doctor` command that checks for version conflicts
4. Consider per-backend Docker images instead of co-installation

#### R2. Complexity Explosion -- 23+ Backends

**Risk**: Going from 15 backends to ~23 doubles the maintenance surface. Each backend needs: implementation, tests, config translation, error handling, docs, template configs.

**Evidence from codebase**:
- Current 15 backends already total 7,166 lines of code
- 8 new backends x ~300-500 LOC each = 2,400-4,000 new LOC
- Each backend interacts with: config models, task registry, data loaders, callbacks, evaluation
- The `_MODALITY_PRIORITY` dict in `registry.py:42-71` must be updated per backend
- The `_BACKEND_EXTRA_MAP` in `registry.py:23-38` must be updated per backend
- The hardcoded fallback set in `config/models.py:506-525` must be updated per backend
- `init_cmd.py` template generation (1,024 lines already) must add new templates

**Impact**: Bug surface area increases super-linearly. A change to `BaseBackend` or `ForgeConfig` now requires testing 23+ backends.

**Mitigation**:
1. Add backends incrementally (1-2 per release, not 8 at once)
2. Require minimum test coverage per backend before merging
3. Refactor the 3-location backend registration (registry, config fallback, extra map) into a single source of truth

#### R3. Plugin System Security

**Risk**: Python entry points execute arbitrary code at import time. The current `_discover_backends()` in `registry.py:194-264` imports every module in the backends package at registry import time. If plugins use the same mechanism, a malicious plugin registered as `forgeml.backends` could execute code when `forge --help` or **any command** runs.

**Evidence from `registry.py:224-255`**:
```python
for finder, module_name, is_pkg in pkgutil.iter_modules(pkg_path):
    ...
    mod = sys.modules.get(full_name)
    if mod is None:
        importlib.import_module(full_name)  # <-- arbitrary code execution
```

**Impact**: Arbitrary code execution on the user's machine during `forge --help`.

**Mitigation**:
1. Plugins should NOT be auto-loaded by default -- require explicit activation in `~/.forgeml/config.yaml`
2. Add `forge plugin enable/disable/list` commands
3. Warn users when loading unsigned/unverified plugins
4. Separate plugin discovery from backend discovery -- don't mix internal and external code paths
5. Consider a plugin allowlist with SHA256 verification

### HIGH -- Severity: High, Likelihood: Medium

#### R4. Cross-Platform -- SpeechBrain, AudioCraft, vLLM are Linux-First

**Risk**: ForgeML is developed and tested on **Windows 11** (evidenced by the git status). SpeechBrain and AudioCraft have partial/no Windows support. vLLM is Linux-only. Yet the codebase serves Windows users.

**Evidence**:
- `cli/__init__.py:28-31` has Windows-specific venv path logic (`Scripts/python.exe`)
- `pyproject.toml:40` has `triton-windows>=2.0.0` for Windows Triton support
- `utils/platform.py` has `detect_os()` function already in use
- vLLM explicitly states "Linux only" in their documentation
- AudioCraft has known issues on Windows (CUDA, audio I/O paths)

**Impact**: Windows/macOS users get confusing errors or silent failures on Linux-only backends.

**Mitigation**:
1. `check_requirements()` on every new backend must check `sys.platform`
2. Error messages must be actionable: "vLLM requires Linux. Use `forge serve llamacpp` instead."
3. Document platform support matrix per backend
4. Don't show Linux-only backends in `forge backends list` on Windows
5. CI matrix must include Windows testing for ALL backends that claim Windows support

#### R5. Docker Image Size

**Risk**: A Docker image with all backends could exceed 20GB. Even per-modality images will be 5-10GB with CUDA dependencies.

**Impact**: Slow CI, slow deployment, high storage costs. Users expecting a "docker pull" experience get 30-minute downloads.

**Mitigation**:
1. Generate minimal Dockerfiles per-model (only the serving runtime, not training deps)
2. Use multi-stage builds: build stage (heavy), runtime stage (minimal)
3. Provide `--runtime cpu|cuda` to skip GPU deps when not needed
4. Base image: `python:3.11-slim`, not `python:3.11`
5. Consider NOT doing Docker at all -- provide a `forge export dockerfile` command that generates a Dockerfile for a specific model, not a universal image

#### R6. Triton Inference Server -- Overkill

**Risk**: Triton is designed for production ML serving at scale (multiple models, GPU scheduling, model ensembles). The target ForgeML user is someone running `forge train llm --config forge.yaml` -- a CLI-first individual developer or small team, not a platform team running Kubernetes.

**Evidence**: Current serving in `cli/serve.py` (206 lines) is just `llama.cpp` subprocess + `ollama` wrapper. Triton requires: model repository layout, `config.pbtxt` files, Docker, NVIDIA runtime. This is a completely different user journey.

**Impact**: High implementation cost (500+ LOC), high user confusion, low adoption.

**Mitigation**: **Cut Triton entirely.** vLLM (text) + Gradio (demo) + llama.cpp (GGUF) covers 95% of use cases.

### MEDIUM -- Severity: Medium, Likelihood: Medium

#### R7. TUI Maintenance Burden

**Risk**: Textual TUI is a separate UI layer that must be kept in sync with 12 CLI commands and their options. Every new command/option needs a corresponding TUI element.

**Evidence**: The CLI already has 12 sub-apps registered in `cli/app.py:79-91`. Each has multiple subcommands. The TUI would need to replicate navigation for: train (5 subcommands), predict (5 subcommands), data (4 subcommands), convert (5 subcommands), eval (5 subcommands), serve (2 subcommands), plus publish, hardware, chat, init, tensorboard, run.

**Impact**: TUI falls out of sync within one release cycle. Two UIs to maintain, test, and document. TUI-specific bugs that don't affect CLI.

**Mitigation**:
1. **Defer TUI to Phase 5 or later**
2. If built, limit to training monitor only (live training progress + hardware utilization)
3. Do NOT replicate CLI navigation -- use TUI only for real-time dashboards
4. Consider if improving Rich CLI output (already used extensively) is sufficient

#### R8. Config Schema Growth

**Risk**: Every new backend and task type adds fields to Pydantic models. `ForgeConfig` already has 18 sub-model classes in `config/models.py` (562 lines). Backend-specific config fields are leaking into shared models.

**Evidence from `config/models.py`**:
- `ModelConfig` has `vae` (diffusers-only), `freeze_vision` (VLM-only), `num_labels` (classification-only), `classifier_dropout` (classification-only) -- 4 backend-specific fields
- `TrainingConfig` has `beta` (DPO-only), `image_size` (vision-only), `mixed_precision` -- more leakage
- All use `extra="forbid"`, so users cannot pass arbitrary backend-specific config

**Impact**: With 8 new backends, each needing 2-5 config fields, `ModelConfig` and `TrainingConfig` become 30+ field grab-bags. Users see confusing validation errors when they use a field that's valid for one backend but not another.

**Mitigation**:
1. Add a `backend_config: dict[str, Any]` field to `ForgeConfig` for backend-specific passthrough
2. Each backend validates its own section from `backend_config`
3. Or use Pydantic discriminated unions keyed on backend name
4. This is a **prerequisite** for Phase 4, not something that can be done later

#### R9. CoreML/TFLite Testing Challenge

**Risk**: CoreML requires macOS for conversion (`coremltools` depends on macOS frameworks). TFLite conversion from PyTorch is fragile (PyTorch -> ONNX -> TF -> TFLite pipeline has many failure modes for custom ops).

**Impact**: Cannot test CoreML in Linux CI. TFLite conversion may fail for many model architectures. Users expect "it just works" but get opaque conversion errors.

**Mitigation**:
1. CoreML: Run on macOS CI runner (GitHub Actions `macos-latest`)
2. TFLite: Use `onnx2tf` which handles more op translations than `tf.lite.TFLiteConverter`
3. **Explicitly document supported model architectures** -- don't claim "all models"
4. Make conversion best-effort with clear error messages and fallback suggestions

#### R10. Backward Compatibility

**Risk**: New task types and backends could break existing config parsing. Changes to `ForgeConfig`, `TaskConfig`, or registry behavior affect all existing workflows.

**Evidence**:
- `TaskConfig` uses `extra="forbid"` -- adding new required fields would break existing configs
- Registry `_MODALITY_PRIORITY` changes could alter auto-backend selection: a user who always got `unsloth` might suddenly get `torchtune`
- New task registrations in `text.py` execute at import time -- adding them changes global state
- The `_get_registered_backend_names()` fallback in `config/models.py` hardcodes backend names -- new backends not in this set cause validation failures during testing

**Impact**: Users' existing `forge.yaml` configs stop working after upgrade.

**Mitigation**:
1. New task registrations go in NEW files (e.g., `text_ext.py`), not by modifying `text.py`
2. New backends have LOWER priority than existing ones in `_MODALITY_PRIORITY`
3. Add a `forge config validate` command that checks existing configs against new schema
4. Comprehensive regression tests: parse all 18 existing templates after every change

### LOW -- Severity: Low/Medium, Likelihood: Low

#### R11. Documentation Site Maintenance

**Risk**: MkDocs site falls out of date as features are added.

**Mitigation**: Auto-generate CLI reference from Typer's help system. Use `mkdocstrings` for API docs. Keep guides minimal and link to template configs.

#### R12. Gradio Dependency Size

**Risk**: Gradio pulls in ~50MB of dependencies including frontend assets.

**Mitigation**: Keep strictly optional. Clear install via `pip install 'forgeml[gradio]'`.

#### R13. Import Time Regression

**Risk**: `_discover_backends()` imports every backend module at registry import time. With 23+ backends, this touches more files, each of which does `lazy_import` checks.

**Evidence**: `registry.py:224-255` iterates all modules via `pkgutil.iter_modules`. Even failed imports take time for the exception + debug logging.

**Mitigation**: Measure import time in CI. Set a budget (e.g., `forge --help` under 1 second). Consider lazy-loading the registry itself.

---

## Part 3: Feature Priority Assessment

### Must Have (Phase 4 Core)

| Priority | Feature | Risk | Value | Justification |
|----------|---------|------|-------|---------------|
| 1 | **CI/CD + Test Suite** | Low | Critical | Foundation for everything else. Current 0.47x test ratio is unacceptable before adding more features. |
| 2 | **Config schema refactor** | Medium | Critical | Add `backend_config: dict` escape hatch BEFORE adding backends. This is tech debt that blocks everything. |
| 3 | **NER, summarization, translation, QA tasks** | Low | High | Follows existing patterns exactly. Low LOC per task. |
| 4 | **torchtune backend** | Medium | High | BSD-3, cleanest API, Meta-maintained. Good first new LLM backend. |
| 5 | **Auto model card enhancement** | Low | Medium | Builds on existing `model_card.py` (222 lines). Low effort. |
| 6 | **Documentation site** | Low | High | Needed to support the growing feature set. Users need reference docs. |

### Should Have (If Capacity Allows)

| Priority | Feature | Risk | Value | Justification |
|----------|---------|------|-------|---------------|
| 7 | **vLLM serving** | Medium | High | High value for production text inference. Linux-only is acceptable. |
| 8 | **Gradio demo** | Low | Medium | Great for showcasing models, quick prototyping. |
| 9 | **CoreML + TFLite export** | Medium | Medium | Clear user demand for mobile deployment. |
| 10 | **Plugin system** | Medium | Medium | Enables community extension. Security must be right. |
| 11 | **Axolotl backend** | Medium-High | Medium | Popular but overlaps with torchtune. Dep conflicts are real. |

### Defer to Phase 5

| Feature | Reason to Defer |
|---------|-----------------|
| **LLaMA-Factory** | Overlaps heavily with Axolotl + torchtune. Three LLM training frameworks is redundant. |
| **SpeechBrain** | Linux-first. Existing Whisper backend covers primary ASR use case. |
| **AudioCraft** | Niche (music generation). Linux-first. Not a training tool need. |
| **Triton Inference Server** | Overkill for CLI users. **Recommend cutting entirely.** |
| **Interactive TUI** | High maintenance cost. Two UIs is a maintenance nightmare. Defer or limit to training monitor. |
| **Docker/OCI packaging** | Users can write their own Dockerfiles. Provide templates instead of automation. |
| **InternVL, Qwen-VL, Florence** | Add incrementally as community requests them. Don't pre-build for hypothetical demand. |

---

## Part 4: What Could Break in Existing Functionality

These are concrete code paths that Phase 4 changes could break:

1. **Registry import order**: New backends imported during `_discover_backends()` (registry.py:224) could have import-time side effects. A backend that raises during module-level code silently disappears.

2. **Config validation**: Adding new backend-specific fields to `ModelConfig` or `TrainingConfig` (which use `extra="forbid"`) could break configs that don't include the new fields with defaults, or worse, configs that include fields meant for a different backend.

3. **Auto-backend selection**: Changing `_MODALITY_PRIORITY` in `registry.py:42-71` changes which backend users get when they specify `backend: auto`. If torchtune is added before `unsloth` in the text priority list, users who relied on auto-selection getting `unsloth` will break.

4. **Dependency conflicts**: The `pyproject.toml` optional deps (lines 22-153) already have overlapping pins. Adding Axolotl/torchtune deps that conflict with existing `trl`/`unsloth` pins will break `pip install 'forgeml[all]'`.

5. **Import time**: More backends = slower `_discover_backends()`, even with lazy imports. Cold start on `forge --help` could exceed user patience.

6. **Test isolation**: New task registrations in `text.py` execute at import time and mutate the global `_registry` dict. Tests that import `text.py` get side effects. The existing `_clear_registry()` helper in `registry.py:258-260` is provided for tests but may not be consistently used.

7. **CLI module bloat**: `predict.py` at 1,702 lines and `train.py` at 1,609 lines are already god modules. Adding 4 new text tasks means 4 new code paths in each. Without refactoring, these files will exceed 2,000 lines.

8. **Template proliferation in init_cmd.py**: Already 1,024 lines with inline YAML template strings. Adding 4 new task templates adds ~200 more lines of inline YAML. This file needs a refactor to external template files.

---

## Part 5: Prerequisite Refactoring Before Phase 4

These refactors should be done BEFORE Phase 4 begins, not during it:

### P1. Config Schema Escape Hatch
Add `backend_config: dict[str, Any]` to `ForgeConfig`. Each backend pulls and validates its own fields from this dict. This eliminates the need to add backend-specific fields to shared models.

### P2. Consolidate Backend Registration Metadata
The current 3-location pattern (registry `_REGISTRY`, `_BACKEND_EXTRA_MAP`, `config/models.py` fallback set) should be consolidated. Each backend should declare its own extra name and priority as class attributes on the `BaseBackend` subclass.

### P3. Split CLI God Modules
`predict.py` (1,702 lines) should be split into per-modality files: `predict_vision.py`, `predict_audio.py`, `predict_ml.py`, `predict_multimodal.py`, `predict_llm.py`. Same for `train.py`. This makes Phase 4 additions natural instead of making bloated files worse.

### P4. Externalize Init Templates
`init_cmd.py` (1,024 lines) has inline YAML strings for every template. Move templates to `configs/templates/` (they're partially there already) and have `init_cmd.py` read from disk.

### P5. Minimum Test Coverage Gate
Enforce a minimum test coverage threshold (e.g., 80% for new code, 60% overall) in CI before any Phase 4 feature merges.

---

## Part 6: License Risks

| Dependency | License | Risk |
|-----------|---------|------|
| Cleanlab (already present) | AGPL-3.0 | **HIGH** -- AGPL requires releasing source of any software that uses it over a network. If ForgeML serves a model trained with Cleanlab validation, AGPL may be triggered. |
| Ultralytics (already present) | AGPL-3.0 | **HIGH** -- Same AGPL concern. Training with Ultralytics backend may trigger AGPL for derived models. |
| Axolotl | Apache-2.0 | Low risk |
| torchtune | BSD-3 | No risk |
| LLaMA-Factory | Apache-2.0 | Low risk |
| SpeechBrain | Apache-2.0 | Low risk |
| AudioCraft | MIT | No risk |
| vLLM | Apache-2.0 | Low risk |
| Gradio | Apache-2.0 | Low risk |
| Textual (TUI) | MIT | No risk |
| coremltools | BSD-3 | No risk |

**Current AGPL contamination**: ForgeML is MIT-licensed but already depends on AGPL-licensed Cleanlab and Ultralytics as optional extras. This is technically permissible since they're optional and not linked, but it creates a gray area. Phase 4 should NOT add any more AGPL dependencies.

---

## Part 7: Recommendations Summary

### Do First (Before Phase 4 Implementation)
1. Refactor config schema (add `backend_config` escape hatch)
2. Split `predict.py` and `train.py` into per-modality modules
3. Set up CI/CD with test coverage enforcement
4. Consolidate backend registration to a single source of truth
5. Externalize init templates from inline YAML

### Do in Phase 4 (11 features, phased)
- **4A**: New text tasks, torchtune, CI/CD, model card enhancement
- **4B**: CoreML, TFLite, vLLM, Gradio
- **4C**: Axolotl, plugin system, docs site

### Cut Entirely
- **Triton Inference Server** -- overkill for the target user
- **LLaMA-Factory** -- redundant with Axolotl + torchtune

### Defer to Phase 5+
- Interactive TUI (Textual)
- Docker/OCI packaging
- SpeechBrain, AudioCraft
- InternVL, Qwen-VL, Florence
