# Phase 4 Master Plan — Power + Polish

## Context

**Feature**: Phase 4 of ForgeML — Power + Polish
**Goals**: Expand backend coverage, add new text tasks, mobile export, production serving, developer experience (TUI, plugins, docs)
**Scope**: 15 features from the design document, prioritized and phased based on multi-perspective analysis
**Codebase**: 26,601 source LOC, 12,636 test LOC, 22 backends, 18+ task types across 5 modalities

### Current State (from Codebase Audit)

| Metric | Value | Concern |
|--------|-------|---------|
| Source LOC | 26,601 | — |
| Test LOC | 12,636 | **0.47x ratio — inadequate** |
| Backend count | 22 files (15 backends) | Phase 4 adds 8 more |
| God modules | `predict.py` (1,702), `train.py` (1,609), `vision_loader.py` (1,512) | Must split before Phase 4 |
| Config models | 18 Pydantic models in 1 file (562 lines) | `extra="forbid"` blocks backend-specific config |
| Backend registration | 3 locations (registry, config fallback set, extra map) | Fragile pattern |
| Untested modules | 20+ source files with no dedicated tests | Risk amplifier |
| Init templates | 1,024 lines of inline YAML | Must externalize |

### Architecture Patterns (from Tech Architect)

- **No new training ABCs needed** — all 8 backends fit existing hierarchy
- **One new serving ABC** — `BaseServingBackend` for vLLM/Triton/Gradio
- **Plugin system** — standard Python entry points (`importlib.metadata`)
- **Config is additive** — 3 new optional Pydantic models, zero breaking changes
- **24 new files, 12 modified files** — complete file inventory in tech-architecture.md

---

## Phase 0 — Prerequisites (Before Phase 4)

**These refactors must be completed first.** The devil's advocate analysis identified systemic issues that Phase 4 will amplify if not addressed.

### Task 0.1: Config Schema Escape Hatch
- Add `backend_config: dict[str, Any] = Field(default_factory=dict)` to `ForgeConfig`
- Each backend validates its own section from `backend_config`
- Eliminates the need to add backend-specific fields to shared models (`ModelConfig.vae`, `ModelConfig.freeze_vision`, etc.)
- **Files**: `src/forgeml/config/models.py`
- **Complexity**: Low-Medium

### Task 0.2: Consolidate Backend Registration
- Move `_BACKEND_EXTRA_MAP` and priority from `registry.py` to class attributes on `BaseBackend`
- Remove hardcoded fallback set in `config/models.py:506-525`
- Single source of truth: the backend class itself declares its extra name and priority
- **Files**: `src/forgeml/backends/base.py`, `registry.py`, `config/models.py`
- **Complexity**: Medium

### Task 0.3: Split CLI God Modules
- Split `predict.py` (1,702 lines) → `predict_llm.py`, `predict_vision.py`, `predict_audio.py`, `predict_ml.py`, `predict_multimodal.py`
- Split `train.py` (1,609 lines) → `train_llm.py`, `train_vision.py`, `train_audio.py`, `train_multimodal.py`, `train_ml.py`
- Keep a thin dispatcher in `predict.py` / `train.py` that imports submodules
- **Files**: `src/forgeml/cli/predict.py`, `train.py`
- **Complexity**: Medium (pure refactor, no behavior change)

### Task 0.4: Externalize Init Templates
- Move inline YAML strings from `init_cmd.py` (1,024 lines) to `configs/templates/`
- `init_cmd.py` reads templates from disk
- **Files**: `src/forgeml/cli/init_cmd.py`, `configs/templates/`
- **Complexity**: Low-Medium

### Task 0.5: CI/CD Foundation + Test Coverage Gate
- GitHub Actions workflow: Python 3.10/3.11/3.12 × ubuntu/windows/macos
- ruff check + format, mypy type checking
- pytest with coverage enforcement (≥80% for new code)
- Backend-specific test matrix with isolated venvs
- **Files**: `.github/workflows/ci.yml`, `.github/workflows/lint.yml`
- **Complexity**: Medium

**Phase 0 Dependencies**: All independent, can parallelize.
**Estimated effort**: 5 tasks, ~2,000 LOC refactored

---

## Phase 4A — New Tasks + First Backend + Model Cards

**Priority**: Must-have. Low risk, high value. Builds on Phase 0 foundation.

### Task 4A.1: Register New Text Tasks (NER, Summarization, Translation, QA)
- Add 4 `register_task()` calls in `src/forgeml/tasks/text.py` (or new `text_nlp.py`)
- New data format handlers: CONLL/BIO (NER), article/summary, parallel corpus, SQuAD
- Add `max_target_length: int | None = None` to `TrainingConfig` for seq2seq tasks
- Config templates: `configs/templates/text-{ner,summarization,translation,qa}.yaml`
- Init support: Update `init_cmd.py` template map, default models, datasets
- Default models: BERT (NER), BART (summarization), NLLB (translation), RoBERTa (QA)
- **Complexity**: Low
- **Tests**: Task registration, config validation, data format parsing, init template generation

### Task 4A.2: torchtune Backend
- New `src/forgeml/backends/torchtune_backend.py` extending `LLMBackend`
- BSD-3 license, cleanest API, Meta-maintained — best first new LLM backend
- Supported tasks: `text/chat`, `text/instruction`, `text/completion`, `text/code`, `text/dpo`
- Config translation: `ForgeConfig` → torchtune recipe config
- Register in `_MODALITY_PRIORITY` at LOWER priority than unsloth/trl (no auto-selection change)
- `pyproject.toml`: Add `torchtune = ["torchtune>=0.3", "torch>=2.0", "transformers>=4.40"]`
- **Complexity**: Medium
- **Tests**: Requirements check, config translation, mocked training, VRAM estimation

### Task 4A.3: Auto Model Card Enhancement
- Extend `src/forgeml/publishing/model_card.py` with per-modality templates
- Auto-metrics from `TrainResult`, dataset info, hardware details
- CLI: `forge publish modelcard --model ./output --template auto`
- **Complexity**: Low
- **Tests**: Template rendering per modality, CLI argument tests

**Phase 4A Dependencies**: Blocked by Phase 0 (especially 0.1 config escape hatch, 0.5 CI/CD)
**Estimated effort**: 3 tasks, ~1,500 LOC new

---

## Phase 4B — Mobile Export + Production Serving

**Priority**: Should-have. Medium risk, high value.

### Task 4B.1: CoreML Export
- New `src/forgeml/export/coreml.py` extending `BaseExporter`
- PyTorch → CoreML via `coremltools` (`ct.convert()`)
- Platform check: macOS only — actionable error on Linux/Windows
- CLI: `forge convert coreml --model ./output --precision float16`
- `pyproject.toml`: Add `coreml = ["coremltools>=7.0"]`
- **Complexity**: Medium
- **Tests**: Export validation (macOS CI runner), CLI tests (all platforms), platform error tests

### Task 4B.2: TFLite Export
- New `src/forgeml/export/tflite.py` extending `BaseExporter`
- PyTorch → ONNX → TF → TFLite via `onnx2tf`
- CLI: `forge convert tflite --model ./output --quantize --delegate gpu`
- `pyproject.toml`: Add `tflite = ["onnx2tf>=1.20", "tensorflow>=2.15"]`
- Explicitly document supported model architectures (don't claim "all models")
- **Complexity**: Medium-High (fragile conversion pipeline)
- **Tests**: Vision model export, validated model list, delegate selection

### Task 4B.3: vLLM Serving Integration
- New `src/forgeml/serving/vllm_server.py` with `BaseServingBackend`
- CLI: `forge serve vllm --model ./output --port 8000 --tensor-parallel 1`
- Pattern matches existing `LlamaCppServer` — subprocess management, health checks
- Platform check: Linux only — actionable error with llama.cpp alternative
- `pyproject.toml`: Add `vllm = ["vllm>=0.4"]`
- **Complexity**: Medium
- **Tests**: Mock subprocess tests, CLI argument tests, platform error tests

### Task 4B.4: Gradio Demo Generator
- New `src/forgeml/serving/gradio_demo.py`
- CLI: `forge serve gradio --model ./output --task auto --port 7860 --share`
- Auto-generate task-appropriate Gradio interface:
  - `text/chat` → `gr.ChatInterface`; `vision/classification` → Image upload + labels
  - `audio/asr` → Audio upload + transcript; `tabular/*` → CSV upload + prediction
- Task auto-detection from model metadata (`config.json`, `model_meta.json`)
- `pyproject.toml`: Add `gradio = ["gradio>=4.0"]`
- **Complexity**: Medium
- **Tests**: App generation per task type, auto-detection logic

**Phase 4B Dependencies**: 4B.1/4B.2 independent. 4B.3/4B.4 independent. All can parallelize.
**Blocked by**: Phase 0 (especially 0.5 CI/CD)
**Estimated effort**: 4 tasks, ~2,000 LOC new

---

## Phase 4C — Extended Backends + Plugin System + Docs

**Priority**: Should-have. Medium-high risk.

### Task 4C.1: Axolotl Backend
- New `src/forgeml/backends/axolotl_backend.py` extending `LLMBackend`
- Config translation: `ForgeConfig` → Axolotl YAML config dict
- Supports all `text/*` tasks including NER, summarization, translation, QA
- Supports DeepSpeed and FSDP for multi-GPU
- `pyproject.toml`: Add `axolotl = ["axolotl>=0.4"]`
- **Risk**: Dep conflicts with torchtune (both depend on transformers, peft) — test in isolated CI venvs
- **Complexity**: Medium-High
- **Tests**: Config translation integration, requirements check, isolated venv CI

### Task 4C.2: Plugin System
- Extend `src/forgeml/backends/registry.py` with entry point discovery via `importlib.metadata.entry_points(group="forgeml.backends")`
- **Security**: Plugins NOT auto-loaded — require explicit activation. Separate plugin discovery from internal backend discovery.
- New `src/forgeml/cli/plugin.py`: `forge plugin list|search|install|uninstall|info|init`
- Plugin naming convention: `forgeml-plugin-<name>` (PyPI)
- Plugin scaffold: `forge plugin init <name>` generates project template
- Error messages distinguish "unknown backend" from "plugin not installed"
- **Complexity**: Medium
- **Tests**: Mock entry point tests, conflict handling, security (no auto-load), scaffold generation

### Task 4C.3: Documentation Site (MkDocs Material)
- `mkdocs.yml` configuration
- Auto-generated CLI reference from Typer help strings
- API docs via `mkdocstrings`
- Guides: getting started, per-modality training, serving, exporting, publishing, pipelines, plugins
- Deploy via GitHub Pages in CI
- `pyproject.toml`: Add `docs = ["mkdocs-material>=9.5", "mkdocstrings[python]>=0.24"]`
- **Complexity**: Medium
- **Tests**: `mkdocs build --strict` in CI

**Phase 4C Dependencies**: 4C.1 depends on 4A.2 (torchtune establishes the pattern). 4C.2/4C.3 independent.
**Blocked by**: Phase 4A
**Estimated effort**: 3 tasks, ~2,500 LOC new

---

## Phase 4D — Stretch Goals (Defer to Phase 5)

Based on devil's advocate analysis, these features have unfavorable cost/benefit ratios:

| Feature | Reason to Defer |
|---------|-----------------|
| **LLaMA-Factory** | Redundant with Axolotl + torchtune. Three LLM training frameworks is excessive. |
| **SpeechBrain** | Linux-first. Existing Whisper backend covers primary ASR use case. |
| **AudioCraft** | Niche (music generation). Linux-first. Not a core training tool need. |
| **InternVL, Qwen-VL, Florence** | Add incrementally as community requests them. Don't pre-build for hypothetical demand. |
| **Interactive TUI (Textual)** | High maintenance cost (two UIs). If built, limit to training monitor only. |
| **Docker/OCI packaging** | Provide Dockerfile templates instead of full automation. Image size concerns. |
| **Triton Inference Server** | **Cut entirely.** Overkill for CLI users. vLLM + llama.cpp + Gradio covers 95% of use cases. |

---

## Dependencies Graph

```
Phase 0 (Prerequisites)
  0.1 Config escape hatch ─────────┐
  0.2 Consolidate registration ────┤
  0.3 Split CLI god modules ───────┼──→ Phase 4A ──→ Phase 4C.1 (Axolotl)
  0.4 Externalize templates ───────┤       │          Phase 4C.2 (Plugins)
  0.5 CI/CD foundation ───────────┘       │          Phase 4C.3 (Docs)
                                          │
                                          └──→ Phase 4B (all independent)
                                                 4B.1 CoreML
                                                 4B.2 TFLite
                                                 4B.3 vLLM
                                                 4B.4 Gradio
```

---

## Task Summary

| Phase | Tasks | New LOC | Risk | Key Deliverables |
|-------|-------|---------|------|-----------------|
| **0** | 5 | ~2,000 (refactor) | Low | Config escape hatch, split god modules, CI/CD, consolidate registration, externalize templates |
| **4A** | 3 | ~1,500 | Low | NER/summarization/translation/QA, torchtune, model cards |
| **4B** | 4 | ~2,000 | Medium | CoreML, TFLite, vLLM, Gradio |
| **4C** | 3 | ~2,500 | Medium-High | Axolotl, plugin system, MkDocs docs site |
| **4D** | 7 | Deferred | High | LLaMA-Factory, SpeechBrain, AudioCraft, multimodal backends, TUI, Docker, Triton |
| **Total** | **15 core + 7 deferred** | **~8,000** | | |

---

## Consolidated Test Plan

### Unit Tests
| Area | Tests |
|------|-------|
| Task registration | All 4 new text tasks parse, register, and have correct default backends |
| Backend requirements | `check_requirements()` for torchtune, Axolotl returns False when lib missing |
| Config translation | ForgeConfig → torchtune recipe, ForgeConfig → Axolotl YAML |
| Config escape hatch | `backend_config` dict passes through to backends, validated per-backend |
| Export validation | CoreML/TFLite `validate()` and `export()` with mocked libs |
| Model card | Template rendering for text, vision, audio, multimodal, tabular modalities |
| Plugin discovery | Entry point mock, conflict handling, security (no auto-load) |
| Serving | vLLM/Gradio server start/stop, health check, CLI args |
| Platform checks | CoreML on Linux → error, vLLM on Windows → error |

### Integration Tests
| Area | Tests |
|------|-------|
| Config round-trip | Load YAML → ForgeConfig → native backend config → validate |
| Template generation | `forge init` for each new task type produces valid, parseable config |
| Export pipeline | CoreML export on macOS runner, TFLite export on Linux |
| Serving lifecycle | vLLM subprocess start → health check → stop (mocked) |
| Gradio app creation | Per-task-type app generation with correct interface layout |
| Backend registration | New backends appear in `forge backends list` with correct availability |

### Edge Case Tests (from Devil's Advocate)
| Case | Test |
|------|------|
| Multiple LLM backends installed | Dep conflict detection in CI (isolated venvs) |
| Windows user + Linux-only backend | Clear error message with alternative suggestion |
| Invalid plugin entry point | Graceful failure, logged warning, no crash |
| Config backward compatibility | All 18 existing config templates still parse after Phase 4 changes |
| Auto-selection stability | Adding new backends doesn't change `_MODALITY_PRIORITY` defaults |
| Import time regression | `forge --help` completes in < 1 second (CI benchmark) |
| God module regression | predict.py and train.py stay under 200 lines each after split |

### Regression Tests
- Parse all 18 existing config templates (text-chat, vision-classification, audio-asr, etc.)
- All existing `forge train/predict/serve/convert` commands unchanged
- `_discover_backends()` still finds all 15 existing backends
- Existing backend auto-selection produces same results as before Phase 4

---

## Risk Register

| ID | Risk | Severity | Likelihood | Mitigation |
|----|------|----------|-----------|------------|
| R1 | Dependency conflicts between LLM backends | Critical | High | Add backends incrementally; isolated CI venvs; `forge doctor` command |
| R2 | Complexity explosion (23+ backends, 0.47x test ratio) | Critical | High | Phase 0 test gate; ship 4A-4C only; coverage enforcement |
| R3 | Plugin system security (arbitrary code exec) | High | Medium | Explicit activation only; separate from internal discovery; allowlist |
| R4 | Cross-platform (vLLM, SpeechBrain Linux-only) | High | Medium | Platform checks in `check_requirements()`; actionable error messages |
| R5 | Config schema growth (`extra="forbid"` trap) | High | High | Phase 0.1 `backend_config` escape hatch (prerequisite) |
| R6 | CLI god modules (predict.py 1,702 lines) | Medium | High | Phase 0.3 split into per-modality files |
| R7 | Backend registration fragility (3 locations) | Medium | High | Phase 0.2 consolidate to class attributes |
| R8 | TUI maintenance burden | Medium | Medium | Deferred to Phase 5 |
| R9 | CoreML/TFLite testing (platform-specific) | Medium | Medium | macOS CI runner; documented model support list |
| R10 | Backward compatibility | Medium | Low | Regression test suite; lower priority for new backends |
| R11 | Import time regression | Low | Medium | CI benchmark; lazy registry if needed |
| R12 | AGPL contamination | Low | Low | No new AGPL deps; document existing Cleanlab/Ultralytics risk |

---

## File Inventory (from Tech Architect)

### New Files (24)
```
src/forgeml/backends/axolotl.py
src/forgeml/backends/torchtune_backend.py
src/forgeml/export/coreml.py
src/forgeml/export/tflite.py
src/forgeml/serving/__init__.py
src/forgeml/serving/base.py           (BaseServingBackend ABC)
src/forgeml/serving/vllm_server.py
src/forgeml/serving/gradio_demo.py
src/forgeml/cli/plugin.py
src/forgeml/tui/__init__.py           (Phase 5)
configs/templates/text-ner.yaml
configs/templates/text-summarization.yaml
configs/templates/text-translation.yaml
configs/templates/text-qa.yaml
tests/unit/test_torchtune.py
tests/unit/test_axolotl.py
tests/unit/test_coreml_export.py
tests/unit/test_tflite_export.py
tests/unit/test_vllm_serve.py
tests/unit/test_gradio_serve.py
tests/unit/test_plugin_system.py
tests/unit/test_model_card.py
.github/workflows/ci.yml
mkdocs.yml
```

### Modified Files (12)
```
src/forgeml/tasks/text.py              (4 new task registrations)
src/forgeml/backends/base.py           (class-level extra name + priority)
src/forgeml/backends/registry.py       (plugin discovery, consolidated registration)
src/forgeml/config/models.py           (backend_config, ServingConfig, max_target_length)
src/forgeml/cli/serve.py               (vllm, gradio commands)
src/forgeml/cli/convert.py             (coreml, tflite commands)
src/forgeml/cli/publish.py             (modelcard command)
src/forgeml/cli/init_cmd.py            (new task templates, externalized YAML)
src/forgeml/cli/predict.py             (split into per-modality, then add NER/QA)
src/forgeml/cli/train.py               (split into per-modality, then add new tasks)
src/forgeml/publishing/model_card.py   (per-modality templates, auto-metrics)
pyproject.toml                         (new optional dep groups)
```

---

## References

### Analysis Files
- [UX Analysis](./ux-analysis.md) — 855 lines. CLI patterns, TUI design, Gradio per-modality UX, plugin UX, init templates, error handling, flag naming, discoverability
- [Technical Architecture](./tech-architecture.md) — 2,237 lines. 17 sections with full code examples: backend ABCs, config models, export/serving design, plugin entry points, TUI architecture, lazy imports, CI/CD, docs site, exception hierarchy, migration strategy
- [Devil's Advocate](./devils-advocate.md) — 413 lines. Codebase audit (god modules, test gaps, config traps), 13 risks ranked by severity, 5 prerequisite refactors, feature priority assessment, license risk analysis, what could break

### Key Source Files
| File | Purpose | Phase 4 Impact |
|------|---------|---------------|
| `src/forgeml/backends/base.py` | Backend ABC hierarchy | Add class-level extra + priority attrs |
| `src/forgeml/backends/registry.py` | Auto-discovery, registration, priority | Plugin discovery, consolidated metadata |
| `src/forgeml/tasks/text.py` | Text task registrations | Add NER, summarization, translation, QA |
| `src/forgeml/config/models.py` | 18 Pydantic models | Add backend_config, ServingConfig, max_target_length |
| `src/forgeml/export/base.py` | BaseExporter ABC | CoreML + TFLite extend this |
| `src/forgeml/cli/serve.py` | llama.cpp + Ollama serving | Add vLLM, Gradio commands |
| `src/forgeml/cli/convert.py` | GGUF + ONNX conversion | Add CoreML, TFLite commands |
| `src/forgeml/cli/predict.py` | 1,702-line god module | Split into per-modality in Phase 0 |
| `src/forgeml/cli/train.py` | 1,609-line god module | Split into per-modality in Phase 0 |
| `src/forgeml/publishing/model_card.py` | Model card generation | Per-modality templates, auto-metrics |
| `pyproject.toml` | 14 optional dep groups | Add ~10 new groups |

### Design Document
- `docs/ForgeML-Design-v2.md` — Phase 4 definition (lines 1590-1604), CLI design (640-732), backend ABCs (1340-1436), library reference (1440-1544)
