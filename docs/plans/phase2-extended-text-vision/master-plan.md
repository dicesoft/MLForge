# Phase 2 Master Implementation Plan — Extended Text + Vision

## Context

**Feature**: Phase 2 of ForgeML — adds extended text training (RLHF/PPO/KTO/ORPO, code, embeddings), vision training (classification, detection, generation), evaluation (lm-eval-harness, GGUF benchmarking), HuggingFace Hub publishing, and ONNX export.

**Goals**: Extend ForgeML from an LLM-only tool to a multi-modality ML training platform while maintaining the simplicity and consistency of Phase 1's CLI/config-driven UX.

**Scope**: 12 features spanning new backends, new CLI commands, new data pipelines, evaluation, publishing, and export.

**Key Decision (from Devil's Advocate)**: Split Phase 2 into **Phase 2a** (Extended Text) and **Phase 2b** (Vision) to reduce risk and deliver incremental value. Phase 2a serves the existing LLM user base with natural extensions. Phase 2b introduces an entirely new modality with different data pipelines, backends, and user personas.

---

## Phase 2a — Extended Text + Evaluation + Publishing (Weeks 5–6)

### Sub-phase 2a.1 — Architectural Foundation (Week 5, Days 1–3)

Refactor core abstractions to support multi-modality before adding features.

| # | Task | Files | Complexity | Notes |
|---|------|-------|-----------|-------|
| 1 | **Make backend validator dynamic** — replace hardcoded `{"auto", "unsloth", "trl"}` with registry-driven validation | `config/models.py`, `backends/registry.py` | Low | Unblocks all new backends |
| 2 | **Add modality-aware backend priority** — group priority by modality in registry (`get_for_task()`) | `backends/registry.py` | Medium | Currently hardcoded `["unsloth", "trl"]` |
| 3 | **Add `VisionBackend` ABC** — intermediate class with `export_onnx()`, no `merge_lora()`/`get_tokenizer()` | `backends/base.py` | Low | Needed before vision backends |
| 4 | **Auto-discover backends** — replace hardcoded imports with `pkgutil.iter_modules()` + try/except | `backends/registry.py`, `backends/__init__.py` | Medium | Prevents import failures for missing optional deps |
| 5 | **Add `method` field to TrainingConfig** — `method: str = "auto"`, backward-compatible | `config/models.py` | Low | Required for PPO/KTO/ORPO/DreamBooth dispatch |
| 6 | **Extend TrainingConfig** — add `beta`, `max_train_steps`, `early_stopping_patience`, `early_stopping_metric`, `mixed_precision` | `config/models.py` | Low | Needed by new trainers |
| 7 | **Add ModelConfig extensions** — `reward_model`, `num_labels`, `classifier_dropout`, `vae`, `freeze_vision` | `config/models.py` | Low | All optional with None defaults |
| 8 | **Add EvaluationConfig, PublishingConfig, ExportConfig** — new Pydantic sub-models with defaults | `config/models.py` | Medium | Add to ForgeConfig with sensible defaults so Phase 1 configs remain valid |
| 9 | **Extract training command helpers** — `_show_training_summary()`, quiet mode setup, CTRL+C handler, next-steps into shared utilities | `cli/train.py`, `cli/_helpers.py` (new) | Medium | Prevents duplication between `train llm` and `train vision` |
| 10 | **Create standalone Rich progress display** — `ForgeProgressDisplay` for non-HF backends | `backends/progress.py` (new) | Medium | Ultralytics/Diffusers don't use HF Trainer |

**Blocked by**: Nothing (foundation work)
**Blocks**: All subsequent sub-phases

### Sub-phase 2a.2 — Extended Text Training (Week 5, Days 3–5)

Add new text task types and TRL-based backends.

| # | Task | Files | Complexity | Notes |
|---|------|-------|-----------|-------|
| 11 | **Register text/code task** — add to task registry with `code_alpaca` format, default `max_seq_length: 8192` | `tasks/text.py`, `config/defaults.py` | Low | Reuses Unsloth/TRL SFT backends |
| 12 | **Add `code_alpaca` data format** — columns: instruction, output, language (optional) | `data/formats.py`, `data/processors.py`, `data/validation.py` | Low | Similar to ALPACA format |
| 13 | **Register text/rlhf task + TRLPPOBackend** — PPO training with reward model | `tasks/text.py`, `backends/trl.py` or `backends/trl_rl.py` (new) | High | PPO has unique train loop: generate → score → optimize |
| 14 | **Register text/kto task + TRLKTOBackend** — KTO with binary preference data | `tasks/text.py`, `backends/trl.py` or `backends/trl_rl.py` | Medium | Uses TRL's KTOTrainer; needs `(prompt, completion, label)` format |
| 15 | **Register text/orpo task + TRLORPOBackend** — ORPO with odds ratio loss | `tasks/text.py`, `backends/trl.py` or `backends/trl_rl.py` | Medium | Same data format as DPO; uses TRL's ORPOTrainer |
| 16 | **Add KTO data format** — columns: prompt, completion, label (bool) | `data/formats.py`, `data/processors.py` | Low | |
| 17 | **Register text/embedding + text/retrieval tasks** | `tasks/text.py` | Low | Default backend: sentence-transformers |
| 18 | **Add sentence-transformers backend** — `SentenceTransformersBackend(BaseBackend)` | `backends/sentence_transformers.py` (new) | High | New backend type; supports MNRL, triplet, CoSENT, Matryoshka losses |
| 19 | **Add triplet and scored_pair data formats** — for embedding training | `data/formats.py`, `data/processors.py`, `data/embedding_loader.py` (new) | Medium | |
| 20 | **Add task defaults for new text tasks** — text/code, text/embedding, text/rlhf, text/kto, text/orpo | `config/defaults.py` | Low | |
| 21 | **Add config templates** — `text-rlhf.yaml`, `text-kto.yaml`, `text-orpo.yaml`, `text-completion.yaml`, `text-code.yaml`, `text-embedding.yaml` | `configs/templates/` | Low | Follow header convention for init menu |
| 22 | **Add config samples** — `qwen-coder-code.yaml`, `bge-embedding.yaml` | `configs/samples/` | Low | |

**Blocked by**: Sub-phase 2a.1
**Blocks**: Nothing directly

### Sub-phase 2a.3 — Evaluation System (Week 6, Days 1–2)

| # | Task | Files | Complexity | Notes |
|---|------|-------|-----------|-------|
| 23 | **Create evaluation module** — `BaseEvaluator` ABC, `EvalResult` dataclass | `evaluation/__init__.py`, `evaluation/base.py`, `evaluation/results.py` (all new) | Low | |
| 24 | **Implement lm-eval-harness evaluator** — wraps `lm_eval.simple_evaluate()` Python API | `evaluation/lm_eval.py` (new) | Medium | Lazy import lm_eval; handle missing dependency gracefully |
| 25 | **Implement GGUF perplexity evaluator** — uses llama.cpp `llama-perplexity` binary via `safe_run()` | `evaluation/perplexity.py` (new) | Medium | Reuse `llamacpp/manager.py` for binary location |
| 26 | **Implement GGUF comparison** — run perplexity across multiple GGUF files, produce Rich comparison table | `evaluation/perplexity.py` | Medium | Showcase feature — invest in table formatting |
| 27 | **Create `forge eval` CLI group** — `eval llm`, `eval gguf-perplexity`, `eval gguf-compare`, `eval gguf-benchmark` | `cli/eval.py` (new), `cli/app.py` | Medium | Register sub-app in app.py |
| 28 | **Add `--list-tasks` to `forge eval llm`** — show available lm-eval benchmark suites | `cli/eval.py` | Low | |

**Blocked by**: Sub-phase 2a.1 (config models)
**Blocks**: Nothing directly

### Sub-phase 2a.4 — Publishing + ONNX Export (Week 6, Days 3–5)

| # | Task | Files | Complexity | Notes |
|---|------|-------|-----------|-------|
| 29 | **Create publishing module** — `publish_to_hub()` using `huggingface_hub.HfApi` | `publishing/__init__.py`, `publishing/hub.py` (new) | Medium | Use `upload_folder()` for chunked upload + resume |
| 30 | **Auto-generate model cards** — template with training config, metrics, hardware info | `publishing/model_card.py` (new) | Medium | |
| 31 | **Create `forge publish hf` CLI** — with auth check, confirmation, progress display | `cli/publish.py` (new), `cli/app.py` | Medium | Check HF_TOKEN before upload; show file count/size |
| 32 | **Create export module** — `BaseExporter` ABC, `ONNXExporter` using `optimum` | `export/__init__.py`, `export/base.py`, `export/onnx.py` (all new) | Medium | Validate export with inference comparison |
| 33 | **Create `forge convert onnx` CLI** — add to existing convert group | `cli/convert.py` | Low | Mirror existing convert subcommand pattern |
| 34 | **Extend `forge init` menu** — add new templates with grouped sections (Text, Vision, Samples) | `cli/init_cmd.py` | Medium | Modality-adaptive backend prompts |
| 35 | **Add pip extra groups** — `[embeddings]`, `[eval]`, `[onnx]`, `[hub]` in pyproject.toml | `pyproject.toml` | Low | Error messages reference these groups |

**Blocked by**: Sub-phase 2a.1
**Blocks**: Phase 2b (publishing/export reused by vision)

### Sub-phase 2a.5 — Phase 2a Testing (Throughout Week 5–6)

| # | Task | Files | Complexity | Notes |
|---|------|-------|-----------|-------|
| 36 | **Config backward compatibility tests** — all Phase 1 configs must still validate | `tests/unit/test_config.py` | Medium | Critical regression gate |
| 37 | **New task registry tests** — text/code, text/rlhf, text/kto, text/orpo, text/embedding | `tests/unit/test_tasks.py` | Low | |
| 38 | **New backend tests** — TRLPPOBackend, TRLKTOBackend, TRLORPOBackend, SentenceTransformersBackend | `tests/unit/test_backends_phase2.py` (new) | Medium | Test name, supported_tasks, check_requirements |
| 39 | **Data format tests** — code_alpaca, kto, triplet, scored_pair column mappings | `tests/unit/test_data.py` | Low | |
| 40 | **CLI help tests** — `forge eval --help`, `forge publish --help`, `forge convert onnx --help` | `tests/unit/test_cli.py` | Low | Must not import heavy packages |
| 41 | **Evaluation tests** — mock lm-eval, test perplexity output parsing, test comparison table | `tests/unit/test_evaluation.py` (new) | Medium | |
| 42 | **Publishing tests** — mock HfApi, test token validation, test error handling | `tests/unit/test_publishing.py` (new) | Medium | |
| 43 | **Template loading tests** — all new template/sample YAMLs parse into valid ForgeConfig | `tests/integration/test_templates.py` | Low | |
| 44 | **Edge case tests** — DPO with identical chosen/rejected, embedding with 0-length text, backend compatibility matrix validation | `tests/unit/test_edge_cases.py` (new) | Medium | From devil's advocate review |

---

## Phase 2b — Vision Training (Weeks 7–8)

### Sub-phase 2b.1 — Vision Data Pipeline (Week 7, Days 1–2)

| # | Task | Files | Complexity | Notes |
|---|------|-------|-----------|-------|
| 45 | **Create vision data module** — `VisionDataFormat` enum, `VisionLoader`, `VisionValidator` | `data/vision_loader.py` (new), `data/formats.py` | High | ImageFolder, COCO, YOLO format support |
| 46 | **Image integrity validation** — verify images before training (PIL.Image.verify), report stats | `data/vision_loader.py` | Medium | Prevents mid-training crashes from corrupt images |
| 47 | **Register vision tasks** — `vision/classification`, `vision/object_detection`, `vision/generation` | `tasks/vision.py` (new), `tasks/__init__.py` | Low | VISION modality already exists in enum |
| 48 | **Add vision task defaults** — image_size, augmentation, batch_size, epochs per vision task | `config/defaults.py` | Low | |
| 49 | **Add "image" → "vision" modality alias** — user-friendly error when `image/classification` is used | `tasks/types.py` or `tasks/registry.py` | Low | From devil's advocate: common user confusion |

**Blocked by**: Phase 2a.1 (architectural foundation)
**Blocks**: Sub-phase 2b.2

### Sub-phase 2b.2 — Vision Backends (Week 7, Days 3–5)

| # | Task | Files | Complexity | Notes |
|---|------|-------|-----------|-------|
| 50 | **Implement VisionClassificationBackend** — HF Trainer + AutoModelForImageClassification + timm models | `backends/vision_classification.py` (new) | High | Uses HF Trainer → Rich callbacks work |
| 51 | **Implement UltralyticsBackend** — YOLO training with config mapping and callback bridge | `backends/ultralytics.py` (new) | High | Custom training loop; suppress YOLO's own progress; AGPL-3.0 license warning |
| 52 | **Implement DiffusersBackend** — LoRA + DreamBooth with custom training loop | `backends/diffusers.py` (new) | Very High | Most complex feature: VAE, text encoder, prior preservation, step-based training |
| 53 | **Create `forge train vision` CLI** — mirror train llm flags, adapted next-steps | `cli/train.py` | Medium | Reuse extracted helpers from 2a.1 |
| 54 | **Add pip extra groups** — `[vision]`, `[ultralytics]`, `[diffusion]` in pyproject.toml | `pyproject.toml` | Low | |

**Blocked by**: Sub-phase 2b.1
**Blocks**: Sub-phase 2b.3

### Sub-phase 2b.3 — Vision Config + Templates (Week 8, Days 1–2)

| # | Task | Files | Complexity | Notes |
|---|------|-------|-----------|-------|
| 55 | **Add vision config templates** — `vision-classification.yaml`, `vision-object-detection.yaml`, `vision-generation.yaml` | `configs/templates/` | Low | |
| 56 | **Add vision config samples** — `vit-imagenet.yaml`, `yolov8-detection.yaml`, `sdxl-lora.yaml` | `configs/samples/` | Low | |
| 57 | **ONNX export for vision models** — extend ONNXExporter for image classification, detection | `export/onnx.py` | Medium | Ultralytics has built-in `model.export(format="onnx")` |
| 58 | **Extend `forge init` for vision** — vision section separator, vision-specific backend prompts | `cli/init_cmd.py` | Low | |

**Blocked by**: Sub-phase 2b.2
**Blocks**: Nothing

### Sub-phase 2b.4 — Phase 2b Testing (Throughout Week 7–8)

| # | Task | Files | Complexity | Notes |
|---|------|-------|-----------|-------|
| 59 | **Vision data pipeline tests** — ImageFolder loading, corrupt image handling, format detection | `tests/unit/test_vision_data.py` (new) | Medium | |
| 60 | **Vision backend tests** — name, supported_tasks, check_requirements for all 3 vision backends | `tests/unit/test_backends_vision.py` (new) | Medium | |
| 61 | **Vision CLI tests** — `forge train vision --help`, config validation for vision tasks | `tests/unit/test_cli.py` | Low | |
| 62 | **ONNX export tests** — test export + validation inference for vision models | `tests/unit/test_onnx_export.py` (new) | Medium | Mock model; compare outputs |
| 63 | **Cross-modality validation tests** — vision task + text backend → error, text task + ultralytics → error | `tests/unit/test_edge_cases.py` | Low | |
| 64 | **Vision template loading tests** — all vision YAMLs parse correctly | `tests/integration/test_templates.py` | Low | |
| 65 | **AGPL license warning test** — verify Ultralytics backend shows license warning | `tests/unit/test_backends_vision.py` | Low | |

---

## Dependencies Graph

```
2a.1 (Foundation) ──┬──→ 2a.2 (Extended Text)
                    ├──→ 2a.3 (Evaluation)
                    ├──→ 2a.4 (Publishing + ONNX)
                    └──→ 2b.1 (Vision Data) ──→ 2b.2 (Vision Backends) ──→ 2b.3 (Vision Config)

2a.5 (Text Tests) runs in parallel with 2a.2–2a.4
2b.4 (Vision Tests) runs in parallel with 2b.1–2b.3
```

---

## Consolidated Test Plan

### Unit Tests (45 tests)
- Config backward compatibility (all Phase 1 configs still valid)
- New task type registration and validation (8 new tasks)
- Backend name, supported_tasks, check_requirements (7 new backends)
- Data format column mappings (6 new formats)
- CLI help output for all new commands (8 commands)
- Evaluation output parsing and table formatting
- Publishing auth validation and error handling
- ONNX export with validation inference
- Vision data loading (ImageFolder, YOLO, corrupt images)
- Cross-modality validation (incompatible task/backend combos)

### Integration Tests (12 tests)
- All new template YAMLs parse into valid ForgeConfig
- All new sample YAMLs parse into valid ForgeConfig
- Backend auto-discovery registers all new backends
- `get_for_task()` returns correct backend for each new task type
- End-to-end config loading with defaults merging for new tasks

### Edge Case Tests (15 tests)
- DPO with identical chosen/rejected
- Embedding with empty anchor text
- Vision dataset with 0-byte images
- GGUF eval with truncated file
- Hub publish with expired token
- Hub publish with read-only token
- ONNX export of quantized model (should error)
- Backend check_requirements performance (<100ms)
- Config with unknown modality suggests correct one
- Windows paths with spaces (fix `_SAFE_PATH_RE` regex)

---

## Risk Register

| # | Risk | Severity | Likelihood | Mitigation |
|---|------|----------|-----------|------------|
| 1 | **Ultralytics AGPL-3.0 license** contaminates ForgeML MIT license | CRITICAL | Medium | Option A: subprocess isolation; Option B: drop YOLO, use HF DETR/Faster R-CNN; Option C: clear docs + separate optional package |
| 2 | **Scope overload** — 12 features, 7 new backends, 3 new CLI groups in 4 weeks | CRITICAL | High | Split into 2a (text, weeks 5–6) and 2b (vision, weeks 7–8); ship 2a first |
| 3 | **Config breaking changes** — design doc proposes `model.base` instead of `model.name`, moves `backend` under `training` | HIGH | High | Keep Phase 1 schema, extend it. Do NOT rename existing fields. Add new fields with defaults. |
| 4 | **Torch version conflicts** across backends (Unsloth pins torch, sentence-transformers pins transformers, Diffusers pins accelerate) | HIGH | Medium | Test dep resolution with `pip check` for all extra combos; pin upper bounds; document compatibility matrix |
| 5 | **Backend import latency** — 8+ backends with heavy imports slow down CLI startup | HIGH | High | Auto-discovery with try/except; `check_requirements()` uses `importlib.util.find_spec()` first (fast); heavy imports only in `train()` |
| 6 | **Data pipeline is text-only** — vision data forced through text pipeline produces unmaintainable code | HIGH | High | Create parallel `data/vision_loader.py`; keep text pipeline unchanged |
| 7 | **PPO/RLHF complexity** — requires reward model, different training loop, more VRAM | HIGH | Medium | Clear error if reward_model missing; accurate VRAM estimates; good defaults |
| 8 | **ONNX export fragility** — custom ops silently replaced, garbage output | MEDIUM | Medium | Always validate with inference comparison; use `optimum` library; clear error on unsupported ops |
| 9 | **HF Hub upload failures** — token expiry mid-upload, rate limiting, network issues | MEDIUM | Medium | Use `huggingface_hub.upload_folder()` (chunked + resume); validate token permissions before upload |
| 10 | **Diffusers backend complexity** — most complex single feature (VAE, text encoder, prior preservation, custom training loop) | HIGH | High | Consider deferring to Phase 3; or implement LoRA-only first, DreamBooth as follow-up |
| 11 | **Windows path spaces** — `_SAFE_PATH_RE` rejects paths with spaces, breaks for many Windows users | MEDIUM | High | Fix in 2a.1: remove regex or use `Path.resolve()` + null byte check only |
| 12 | **Rich callback incompatibility** — non-HF backends can't use `RichProgressCallback` | MEDIUM | Certain | Create `ForgeProgressDisplay` standalone progress (task 10); bridges in each non-HF backend |

---

## References

- [UX Analysis](ux-analysis.md) — CLI design, config UX, error messages, progressive disclosure, test suggestions
- [Technical Architecture](tech-architecture.md) — backend ABCs, task registry, config models, eval/publish/export modules, file structure
- [Devil's Advocate Review](devils-advocate.md) — scope risk, AGPL license, dependency conflicts, backward compatibility, security, edge cases
- [Design Document v2](../../ForgeML-Design-v2.md) — full specification, config examples, library comparisons, roadmap

### Key Source Files (Current)
- `src/forgeml/backends/base.py` — BaseBackend/LLMBackend ABCs
- `src/forgeml/backends/registry.py` — backend registry with hardcoded priority
- `src/forgeml/config/models.py` — Pydantic config models
- `src/forgeml/config/defaults.py` — task-specific defaults
- `src/forgeml/tasks/text.py` — task registry
- `src/forgeml/data/formats.py` — DataFormat enum
- `src/forgeml/data/processors.py` — format-specific processors
- `src/forgeml/cli/train.py` — train llm command
- `src/forgeml/cli/app.py` — root CLI app
- `pyproject.toml` — dependencies and extras
