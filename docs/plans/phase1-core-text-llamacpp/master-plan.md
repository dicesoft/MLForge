# ForgeML Phase 1 — Master Implementation Plan

## Core Text + llama.cpp

**Synthesized from**: UX Analysis, Technical Architecture, Devil's Advocate Review
**Date**: 2026-02-26
**Status**: Ready for implementation approval

---

## 1. Context

### Goal
Deliver a working CLI that can fine-tune an LLM (SFT + QLoRA), convert to GGUF, quantize, serve via llama.cpp/Ollama, and chat — end-to-end on a single GPU.

### Scope (from design doc)
- CLI skeleton (Typer + Rich), task taxonomy system
- Hardware auto-detection with task-aware recommendations
- Config system (YAML + Pydantic validation + task templates)
- Unsloth backend (SFT + QLoRA for text/chat, text/instruction)
- TRL backend (SFT + DPO)
- HF datasets integration with format auto-detection
- MLflow + TensorBoard monitoring
- Full llama.cpp integration: auto-install, build, convert, quantize, imatrix, serve
- Ollama Modelfile generation + registration
- Commands: `forge init`, `forge train llm`, `forge convert gguf`, `forge convert quantize`, `forge serve llamacpp`, `forge serve ollama`, `forge chat`, `forge hardware`

### Scope Adjustment (from devil's advocate)
The original Phase 1 scope requires **40-55 person-days** — too much for 4 weeks at the current state (40 lines of stub code, zero reusable logic). Following the devil's advocate recommendation, Phase 1 is **split into two sub-phases** with clear scope reductions:

| Cut from Phase 1 | Reason | Moved to |
|---|---|---|
| MLflow monitoring | TensorBoard comes free with HF Trainer | Phase 2 |
| imatrix generation | Advanced feature, not needed for MVP | Phase 2 |
| Batch quantization | Single quant works; batch is convenience | Phase 2 |
| llama.cpp build-from-source | Use pre-built binaries for Phase 1 | Phase 2 (advanced option) |
| Full task taxonomy system | Only 3-4 task types needed in Phase 1 | Phase 2 |
| Format auto-detection | Explicit format in config is fine for MVP | Phase 2 |
| JSON Schema generation | Pydantic gives validation; schema is bonus | Phase 2 |
| Config inheritance/templates system | Flat configs per run are sufficient | Phase 2 |

### Current State
| File | Status |
|------|--------|
| `src/forgeml/__init__.py` | 3 lines — version only |
| `src/forgeml/cli.py` | 40 lines — 3 Click stubs (train, finetune, eval) |
| `pyproject.toml` | Has click, pyyaml, rich; basic ruff/mypy/pytest |
| `configs/example.yaml` | Legacy flat config — **replace** |
| `tests/test_cli.py` | 2 Click tests — **rewrite** |

This is a **greenfield build**. No reusable logic exists.

---

## 2. Key Design Decisions

These decisions were synthesized across all three analyses:

| Decision | Choice | Rationale |
|---|---|---|
| CLI framework | **Typer** (start fresh, not "migrate") | Design doc mandates it; existing Click code is trivial; Typer gives type annotations + Rich integration |
| Entry point | `forge` (primary) + `forgeml` (alias) | Design doc uses `forge` everywhere; verify PyPI availability |
| Config validation | **Pydantic v2 only** | Single source of truth; JSON Schema auto-generated; no parallel type systems |
| Backend abstraction | **Concrete classes first** | Only 2 backends; extract ABC after both work (avoid premature abstraction) |
| llama.cpp delivery | **Pre-built binaries** (Phase 1), source build (Phase 2) | Eliminates CMake/compiler/CUDA Toolkit dependency chain on Windows |
| Monitoring | **TensorBoard only** (Phase 1), MLflow (Phase 2) | TensorBoard is zero-config with HF Trainer |
| YAML parsing | **`yaml.safe_load()` exclusively** | Security: prevents arbitrary code execution from malicious configs |
| Subprocess calls | **Never `shell=True`** | Security: prevents command injection |
| Heavy imports | **Lazy only** | CLI must boot <200ms; `torch`, `transformers`, etc. loaded on demand |
| Task types | **Hardcoded list** for Phase 1 (text/chat, text/instruction, text/dpo) | Full taxonomy is over-engineering for 3 task types |

---

## 3. Implementation Phases

### Phase 1a — Foundation + Training (Stages 1-4)

**Goal**: `forge train llm --config chat.yaml` works end-to-end on a single NVIDIA GPU.

#### Stage 1: Project Infrastructure (2-3 days)
**Blocks**: Everything else

| # | Task | Files | Complexity | Notes |
|---|------|-------|-----------|-------|
| 1.1 | Rewrite `pyproject.toml` — switch to Typer, add pydantic, platformdirs, reorganize optional deps | `pyproject.toml` | S | See tech-arch Appendix A for target |
| 1.2 | Create exception hierarchy | `src/forgeml/exceptions.py` | S | `ForgeError`, `ConfigError`, `BackendError`, `HardwareError`, `LlamaCppError` |
| 1.3 | Create constants module | `src/forgeml/constants.py` | S | `FORGEML_HOME`, `DEFAULT_CONFIG`, version |
| 1.4 | Create utils package | `src/forgeml/utils/__init__.py`, `imports.py`, `subprocess.py`, `paths.py`, `platform.py` | S | Lazy import helper, safe subprocess runner, `~/.forgeml` path management |
| 1.5 | Update `__init__.py` | `src/forgeml/__init__.py` | S | Lazy imports, public API |
| 1.6 | Delete old `cli.py` and `configs/example.yaml` | — | S | No longer compatible |
| 1.7 | Unit tests for utils | `tests/unit/test_utils.py` | S | Test imports, paths, platform detection |

**Gate**: `pip install -e ".[dev]"` succeeds. Utils tests pass.

#### Stage 2: Config System + Task Types (3-4 days)
**Blocks**: Stages 3, 4, 5, 6

| # | Task | Files | Complexity | Notes |
|---|------|-------|-----------|-------|
| 2.1 | Task type system — `Modality` enum, `TaskType` dataclass, `TaskInfo` | `src/forgeml/tasks/types.py` | S | Immutable, `from_string("text/chat")` parser |
| 2.2 | Task registry — singleton, register/get/list | `src/forgeml/tasks/registry.py` | S | Simple dict-based lookup |
| 2.3 | Register Phase 1 text tasks — chat, instruction, completion, dpo | `src/forgeml/tasks/text.py` | S | Hardcoded list of supported formats and default backends |
| 2.4 | Pydantic config models — `ForgeConfig` root, `TaskConfig`, `ModelConfig`, `LoRAConfig`, `TrainingConfig`, `DatasetConfig`, `OutputConfig`, `MonitoringConfig`, `LlamaCppConfig`, `OllamaConfig` | `src/forgeml/config/models.py` | M | Validators for task/backend compat, learning rate > 0, etc. |
| 2.5 | Config loader — YAML safe_load + Pydantic validation + CLI override merging | `src/forgeml/config/loader.py` | M | `_deep_merge()` for CLI overrides; priority: CLI > YAML > defaults |
| 2.6 | Config defaults per task type | `src/forgeml/config/defaults.py` | S | Python dicts, not YAML files |
| 2.7 | Template configs to ship | `configs/templates/text-chat.yaml`, `text-instruction.yaml`, `text-dpo.yaml` | S | Working examples users can copy-edit |
| 2.8 | Unit tests for config + tasks | `tests/unit/test_config.py`, `tests/unit/test_tasks.py` | M | Valid configs, invalid configs, edge cases (negative LR, batch_size=0), type coercion |
| 2.9 | Test fixture configs | `tests/fixtures/configs/valid_*.yaml`, `invalid_*.yaml` | S | Reusable across all test modules |

**Gate**: Config loads, validates, and rejects bad input with clear error messages. Task registry resolves `text/chat` -> backend info.

#### Stage 3: CLI Skeleton + Hardware + Init (3-4 days)
**Blocks**: Stages 5, 6

| # | Task | Files | Complexity | Notes |
|---|------|-------|-----------|-------|
| 3.1 | Typer app factory — root app, sub-apps (train, convert, serve) | `src/forgeml/cli/__init__.py`, `cli/app.py` | M | `no_args_is_help=True`, `rich_markup_mode="rich"` |
| 3.2 | Shared callbacks — version, verbosity | `src/forgeml/cli/callbacks.py` | S | `-V/--version`, `-v/--verbose`, `--quiet`, `--no-color` |
| 3.3 | Rich console singleton + formatting helpers | `src/forgeml/cli/console.py` | M | Color palette (UX analysis: green=success, red=error, yellow=warning, cyan=info), always pair color with symbols for a11y |
| 3.4 | Hardware detection — GPU/CPU/RAM via torch.cuda + nvidia-smi fallback | `src/forgeml/hardware/detection.py`, `hardware/types.py` | M | `HardwareInfo`, `GPUInfo` dataclasses; report total and available VRAM |
| 3.5 | Hardware recommendation matrix | `src/forgeml/hardware/matrix.py` | S | Maps VRAM -> model size, batch size, quant level per task type |
| 3.6 | `forge hardware` command | `src/forgeml/cli/hardware.py` | S | Rich table output, `--json` mode, `--task` filter for recommendations |
| 3.7 | `forge init` command — project scaffolding + template YAML generation | `src/forgeml/cli/init_cmd.py` | M | Interactive wizard (inquirer-style prompts) with `--no-interactive` fallback; creates project dir, forge.yaml, .gitignore |
| 3.8 | `forge train llm` command (stub) — wired to config loading only | `src/forgeml/cli/train.py` | S | Loads config, validates, prints summary, exits. Real training wired in Stage 4. |
| 3.9 | Unit tests for CLI | `tests/unit/test_cli.py` | M | Typer test client, `--help` on all commands, `--version`, error cases |
| 3.10 | Unit tests for hardware | `tests/unit/test_hardware.py` | M | Mock nvidia-smi, mock torch.cuda |

**Gate**: `forge --help` boots <200ms. `forge init my-project --template text/chat` creates valid project. `forge hardware` shows GPU info or graceful "no GPU" message.

#### Stage 4: Training Backends + Data Layer (5-7 days)
**Blocks**: Stage 5 (for convert/serve to have a model to work with)

| # | Task | Files | Complexity | Notes |
|---|------|-------|-----------|-------|
| 4.1 | Backend base classes — `BaseBackend`, `LLMBackend` | `src/forgeml/backends/base.py` | M | ABC with `name()`, `supported_tasks()`, `check_requirements()`, `train()`, `estimate_resources()` |
| 4.2 | `TrainResult` dataclass | `src/forgeml/backends/result.py` | S | model_path, metrics, run_id, artifacts, duration |
| 4.3 | Training callback protocol | `src/forgeml/backends/callbacks.py` | S | `on_train_begin`, `on_step`, `on_epoch_end`, `on_log`, `on_save` |
| 4.4 | Backend registry — discover + instantiate | `src/forgeml/backends/registry.py` | S | Auto-register Unsloth + TRL, `get_for_task()` with availability check |
| 4.5 | Data loader — HF datasets + local JSONL/CSV | `src/forgeml/data/loader.py` | M | `load_dataset()` wrapper; validate HF token for gated models before download; show Rich progress bar |
| 4.6 | Data format definitions | `src/forgeml/data/formats.py` | S | ChatML, Alpaca, ShareGPT, DPO pairs column mappings |
| 4.7 | Data processors — text formatters per format | `src/forgeml/data/processors.py` | M | Apply chat template, tokenize, truncate to max_seq_length |
| 4.8 | Data validation | `src/forgeml/data/validation.py` | S | Check required columns exist, warn on empty samples, validate schema before training |
| 4.9 | Unsloth backend — full SFT + QLoRA training | `src/forgeml/backends/unsloth.py` | L | `FastLanguageModel.from_pretrained()`, LoRA setup, SFT training, LoRA merge, checkpoint saving. Catch OOM with actionable suggestion. |
| 4.10 | TRL backend — SFT training | `src/forgeml/backends/trl.py` | L | `SFTTrainer` integration, tokenization pipeline, works on CPU/MPS (fallback for non-NVIDIA) |
| 4.11 | TRL backend — DPO training | `src/forgeml/backends/trl.py` (extend) | L | `DPOTrainer` integration, paired data handling |
| 4.12 | TensorBoard monitoring callback | `src/forgeml/monitoring/tensorboard.py`, `monitoring/callbacks.py` | S | Thin wrapper, already integrated with HF Trainer |
| 4.13 | Wire `forge train llm` — connect CLI to config to backend to monitoring | `src/forgeml/cli/train.py` (extend) | M | Pre-training validation summary (UX: show model, dataset, VRAM estimate, ask confirmation), Ctrl+C saves checkpoint |
| 4.14 | Training progress UX — Rich live display during training | `src/forgeml/cli/console.py` (extend) | M | Progress bar, step/epoch counter, loss display, ETA |
| 4.15 | Test fixtures — tiny datasets | `tests/fixtures/datasets/tiny_chat.jsonl`, `tiny_alpaca.jsonl`, `tiny_dpo.jsonl` | S | 10-20 samples each |
| 4.16 | Unit tests for backends (mocked) | `tests/unit/test_backends.py` | M | Mock torch/unsloth/trl, test config parsing, argument construction |
| 4.17 | Unit tests for data layer | `tests/unit/test_data.py` | M | Test loading, format detection, processing, validation |
| 4.18 | Integration test — TRL SFT on CPU with tiny-gpt2 | `tests/integration/test_training_cpu.py` | M | ~30s smoke test, validates full pipeline without GPU |

**Gate**: `forge train llm --config chat.yaml` runs a complete training loop with Unsloth (or TRL on CPU), logs to TensorBoard, produces a merged model. Ctrl+C saves checkpoint. OOM gives actionable error.

---

### Phase 1b — llama.cpp + Serving (Stages 5-6)

**Goal**: `forge convert gguf` -> `forge convert quantize` -> `forge serve ollama` -> `forge chat` works end-to-end.

#### Stage 5: llama.cpp Integration (4-5 days)
**Depends on**: Stage 1 (utils), Stage 2 (config)

| # | Task | Files | Complexity | Notes |
|---|------|-------|-----------|-------|
| 5.1 | llama.cpp types — `QuantType` enum, build config dataclasses | `src/forgeml/llamacpp/types.py` | S | All 18 quant types from design doc |
| 5.2 | LlamaCppManager — binary download + installation | `src/forgeml/llamacpp/manager.py` | L | Download pre-built binaries from GitHub releases for platform/GPU; cache in `~/.forgeml/llama.cpp/bin/`; verify checksums; detect platform (Win/Linux/macOS) and GPU backend (CUDA/Metal/CPU) |
| 5.3 | GGUF converter — HF-to-GGUF conversion | `src/forgeml/llamacpp/converter.py` | M | Wrap `convert_hf_to_gguf.py` via subprocess (argument list, never shell=True); validate model path exists; check disk space before starting |
| 5.4 | GGUF quantizer — single quant type conversion | `src/forgeml/llamacpp/converter.py` (extend) | M | Wrap `llama-quantize`; atomic file operations (write to temp, rename on success); clean up partial files on failure/interrupt |
| 5.5 | `forge convert gguf` command | `src/forgeml/cli/convert.py` | M | `--model`, `--output`, `--type f16/bf16/q8_0`; show progress, disk space warning |
| 5.6 | `forge convert quantize` command | `src/forgeml/cli/convert.py` (extend) | M | `--input`, `--output`, `--quant q4_k_m`; progress bar; warn about expected output size |
| 5.7 | Unit tests for llama.cpp (mocked subprocess) | `tests/unit/test_llamacpp.py` | M | Test argument construction, platform detection, error handling |

**Gate**: `forge convert gguf --model ./merged --type f16` produces valid GGUF. `forge convert quantize --input model-f16.gguf --quant q4_k_m` produces quantized GGUF.

#### Stage 6: Serving + Chat (3-4 days)
**Depends on**: Stage 5

| # | Task | Files | Complexity | Notes |
|---|------|-------|-----------|-------|
| 6.1 | llama.cpp server wrapper — subprocess lifecycle management | `src/forgeml/llamacpp/server.py` | M | Start/stop server, health check, port conflict detection, clean shutdown on exit |
| 6.2 | llama.cpp chat wrapper — interactive CLI | `src/forgeml/llamacpp/chat.py` | M | Stdin/stdout piping to `llama-cli`, streaming token output, system prompt support |
| 6.3 | Ollama integration — Modelfile generation + `ollama create` | `src/forgeml/llamacpp/ollama.py` | S | Template auto-detection from GGUF metadata, parameter injection, verify Ollama is installed |
| 6.4 | `forge serve llamacpp` command | `src/forgeml/cli/serve.py` | M | `--model`, `--port`, `--ctx-size`, `--gpu-layers`; show server URL + health status |
| 6.5 | `forge serve ollama` command | `src/forgeml/cli/serve.py` (extend) | S | `--model`, `--name`; generate Modelfile, call `ollama create`, show run instruction |
| 6.6 | `forge chat` command | `src/forgeml/cli/chat.py` | M | `--model`, `--system`; interactive REPL with streaming output; Rich markdown rendering |
| 6.7 | Unit tests for serving | `tests/unit/test_serving.py` | M | Mock subprocess, test port detection, test Modelfile generation |
| 6.8 | End-to-end integration test | `tests/integration/test_e2e_pipeline.py` | M | train -> convert -> quantize -> serve (mocked subprocess for llama.cpp) |

**Gate**: Full pipeline works: `forge train llm` -> `forge convert gguf` -> `forge convert quantize` -> `forge serve ollama` -> `forge chat`. Ollama model created and runnable.

---

## 4. Dependency Graph

```
Stage 1: Infrastructure
    |
    v
Stage 2: Config + Tasks --------+
    |                             |
    v                             v
Stage 3: CLI + Hardware      Stage 5: llama.cpp
    |                             |
    v                             v
Stage 4: Backends + Data     Stage 6: Serving + Chat
    |                             |
    +----------> E2E <-----------+
```

**Critical path**: Stage 1 -> Stage 2 -> Stage 4 (training must work before conversion makes sense)

**Parallelizable**:
- Stages 3 and 5 can run in parallel (both depend on Stage 2, not on each other)
- Stage 4 and Stage 5 can be developed concurrently by different developers

---

## 5. Package Structure (Final)

```
src/forgeml/
├── __init__.py
├── exceptions.py
├── constants.py
├── cli/
│   ├── __init__.py
│   ├── app.py
│   ├── callbacks.py
│   ├── console.py
│   ├── train.py
│   ├── convert.py
│   ├── serve.py
│   ├── chat.py
│   ├── hardware.py
│   └── init_cmd.py
├── config/
│   ├── __init__.py
│   ├── models.py
│   ├── loader.py
│   └── defaults.py
├── tasks/
│   ├── __init__.py
│   ├── types.py
│   ├── registry.py
│   └── text.py
├── backends/
│   ├── __init__.py
│   ├── base.py
│   ├── result.py
│   ├── callbacks.py
│   ├── registry.py
│   ├── unsloth.py
│   └── trl.py
├── data/
│   ├── __init__.py
│   ├── loader.py
│   ├── formats.py
│   ├── processors.py
│   └── validation.py
├── llamacpp/
│   ├── __init__.py
│   ├── types.py
│   ├── manager.py
│   ├── converter.py
│   ├── server.py
│   ├── chat.py
│   └── ollama.py
├── hardware/
│   ├── __init__.py
│   ├── detection.py
│   ├── matrix.py
│   └── types.py
├── monitoring/
│   ├── __init__.py
│   ├── tensorboard.py
│   └── callbacks.py
└── utils/
    ├── __init__.py
    ├── imports.py
    ├── subprocess.py
    ├── paths.py
    └── platform.py
```

**Total: ~40 new Python files** (down from ~55 after scope cuts)

---

## 6. Test Plan

### Test Structure

```
tests/
├── unit/
│   ├── test_utils.py           # Import helpers, path resolution, platform detection
│   ├── test_config.py          # Config loading, validation, merging, edge cases
│   ├── test_tasks.py           # Task registry, type parsing, resolution
│   ├── test_cli.py             # CLI argument parsing, help, version, error handling
│   ├── test_hardware.py        # Hardware detection (mocked nvidia-smi, mocked torch.cuda)
│   ├── test_backends.py        # Backend registry, requirements checks (mocked)
│   ├── test_data.py            # Data loading, format processing, validation
│   ├── test_llamacpp.py        # llama.cpp manager, converter args (mocked subprocess)
│   └── test_serving.py         # Server lifecycle, port detection, Modelfile generation
├── integration/
│   ├── test_training_cpu.py    # TRL SFT on tiny-gpt2, CPU, ~30s
│   └── test_e2e_pipeline.py    # Full pipeline (mocked llama.cpp subprocess)
└── fixtures/
    ├── configs/
    │   ├── valid_chat.yaml
    │   ├── valid_instruction.yaml
    │   ├── valid_dpo.yaml
    │   ├── invalid_missing_model.yaml
    │   ├── invalid_bad_lr.yaml
    │   └── invalid_conflicting_backend.yaml
    └── datasets/
        ├── tiny_chat.jsonl     # 10 ChatML samples
        ├── tiny_alpaca.jsonl   # 10 Alpaca samples
        └── tiny_dpo.jsonl      # 10 DPO pairs
```

### Test Categories (from all three analyses)

| Source | Category | Tests | Priority |
|--------|----------|-------|----------|
| Tech Arch | Config validation — valid/invalid YAML, type coercion, missing fields, extra fields | ~15 tests (parametrized) | P0 |
| Tech Arch | Task type resolution — parse, register, lookup, unknown task errors | ~8 tests | P0 |
| UX | CLI smoke tests — every command has `--help`, `--version` works, error formatting | ~12 tests | P0 |
| Devil's Advocate | Security — `yaml.safe_load()` used everywhere, no `shell=True` in subprocesses | ~5 tests + lint rule | P0 |
| Tech Arch | Backend registry — registration, availability checks, task->backend resolution | ~8 tests | P1 |
| UX | Error handling — OOM message, missing dep message, network failure message | ~10 tests | P1 |
| Tech Arch | Data loading — HF datasets, local JSONL, format detection, column validation | ~12 tests | P1 |
| Devil's Advocate | Edge cases — empty dataset, model name typo, disk full, NaN loss detection | ~8 tests | P1 |
| UX | Output formatting — Rich table rendering, progress bars, JSON output mode | ~6 tests | P2 |
| Tech Arch | Hardware detection — NVIDIA detected, no GPU graceful, multi-GPU | ~6 tests | P2 |
| Devil's Advocate | Cross-platform — pathlib usage, Windows paths with spaces, CRLF handling | ~5 tests | P2 |
| Tech Arch | Integration — TRL SFT CPU smoke test with tiny-gpt2 | 1 test (~30s) | P1 |

### CI Strategy

- **Standard CI (GitHub Actions, no GPU)**: All unit tests + mocked integration tests
- **GPU CI (self-hosted or cloud GPU runner)**: Full Unsloth training integration test
- **Never in CI**: Real LLM downloads — use `sshleifer/tiny-gpt2` or similar

---

## 7. Risk Register

### Critical Risks

| ID | Risk | Impact | Mitigation |
|---|---|---|---|
| R1 | **Phase 1 overscoped** — 40-55 person-days for 4-week target | Shipping half-finished, untested code | Split into Phase 1a/1b; cut MLflow, imatrix, batch quant, source build |
| R2 | **Unsloth CUDA compatibility** — exact PyTorch/CUDA/bitsandbytes version combos; NVIDIA-only | Users hit cryptic import errors; non-NVIDIA users blocked | Pin versions in pyproject.toml; `check_requirements()` before training; TRL as CPU/MPS fallback |
| R3 | **Dependency conflict hell** — torch + transformers + trl + unsloth + bitsandbytes + peft | Silent failures, import errors, version mismatches | Pin strict version ranges; test in clean venv in CI; document known-good combos |
| R4 | **llama.cpp on Windows** — requires VS Build Tools, CMake, CUDA Toolkit for source build | 90% of Windows users cannot build from source | Use pre-built binaries from GitHub releases; defer source build to Phase 2 |
| R5 | **Cannot test GPU training in CI** — standard CI has no GPU | Training bugs ship untested | Mock backends in unit tests; TRL CPU smoke test; GPU runner for integration |

### High Risks

| ID | Risk | Impact | Mitigation |
|---|---|---|---|
| R6 | VRAM estimation unreliable — model/seq_length/batch interaction is complex | Users OOM after 200 steps | `--dry-run` mode; catch `torch.cuda.OutOfMemoryError` with suggestion; frequent checkpoints |
| R7 | HF Hub rate limiting / gated model auth | Download fails mid-training | Validate HF token for gated models before download; `huggingface_hub` library handles resume/caching |
| R8 | Cross-platform GPU detection | Wrong recommendations on WSL2, containers, multi-GPU | Use `torch.cuda` as primary; `nvidia-smi` as fallback; report available (not just total) VRAM |
| R9 | Config system over-engineered | Weeks spent on infrastructure instead of training | Pydantic only (no JSON Schema); flat configs per run; defer templates/inheritance |
| R10 | Subprocess injection via user-supplied paths | Command injection vulnerability | Never use `shell=True`; validate model names with regex; use `pathlib.Path` for all paths |

### Medium Risks

| ID | Risk | Impact | Mitigation |
|---|---|---|---|
| R11 | `convert_hf_to_gguf.py` is a moving target | Conversion breaks with new llama.cpp versions | Pin to release tags; test against Llama, Mistral, Qwen architectures |
| R12 | Large file handling (GGUF = 2-50 GB) | Disk full, corrupt partial files | Check disk space; atomic writes (temp + rename); clean up on failure |
| R13 | Python 3.13 compatibility unknown | Install succeeds but import fails | Set `requires-python = ">=3.10,<3.13"` until verified |
| R14 | YAML deserialization attacks | Arbitrary code execution from malicious config | `yaml.safe_load()` exclusively; ruff lint rule to flag `yaml.load` |
| R15 | bitsandbytes broken on Windows native | QLoRA fails for Windows users | Document WSL2 requirement; fallback to `quantization: "none"` with warning |

---

## 8. UX Standards (from UX analysis)

### Console Output

- **Color palette**: Green=success, Red=error, Yellow=warning, Cyan=info, Bold=emphasis
- **Always pair color with symbols**: `[green]✓[/]`, `[red]✗[/]`, `[yellow]⚠[/]`, `[cyan]ℹ[/]` (color-blind accessible)
- **Support**: `--no-color` flag and `NO_COLOR` env var on every command
- **Support**: `--json` output mode on every command for scripting
- **Verbosity**: `--quiet` (errors only), default (normal), `-v` (verbose), `-vv` (debug)

### Error Handling

- **Never show raw Python tracebacks** in normal mode (only with `-vv`)
- **Every error must include**: What went wrong + Why + How to fix
- **Exit codes**: 0=success, 1=general, 2=config, 3=backend, 4=network, 5=hardware, 6=llamacpp, 10=interrupt

### Key UX Patterns

1. **Pre-training validation summary**: Show model, dataset, VRAM estimate, and ask for confirmation before training starts
2. **"Next steps" on every command output**: After `forge train`, show `forge convert gguf` command to run next
3. **Graceful Ctrl+C**: Save checkpoint, show resume instruction
4. **llama.cpp auto-install is consent-based**: Never silently clone/build; ask user first
5. **Streaming token output** in `forge chat`
6. **Interactive `forge init` wizard** with `--no-interactive` fallback

---

## 9. Security Checklist

From the devil's advocate security analysis — enforced throughout all stages:

- [ ] `yaml.safe_load()` used exclusively — never `yaml.load()`
- [ ] All subprocess calls use argument lists — never `shell=True`
- [ ] User-supplied model names/paths sanitized (regex: `[a-zA-Z0-9_\-./]`)
- [ ] API keys/tokens never logged to TensorBoard
- [ ] HF token read from `HF_TOKEN` env var, never from config files
- [ ] Temporary files created with `tempfile.mkdtemp()` + secure permissions
- [ ] Default to SafeTensors format when loading models; warn on `.bin` files
- [ ] llama.cpp binaries verified via checksums after download
- [ ] `.forgeml/` added to `.gitignore` template in `forge init`

---

## 10. Summary

### Phase Overview

| Phase | Stage | Description | Tasks | Effort | Dependencies |
|-------|-------|-------------|-------|--------|-------------|
| **1a** | 1 | Project Infrastructure | 7 | 2-3 days | None |
| **1a** | 2 | Config System + Task Types | 9 | 3-4 days | Stage 1 |
| **1a** | 3 | CLI Skeleton + Hardware + Init | 10 | 3-4 days | Stage 2 |
| **1a** | 4 | Training Backends + Data Layer | 18 | 5-7 days | Stage 2 |
| **1b** | 5 | llama.cpp Integration | 7 | 4-5 days | Stage 1, 2 |
| **1b** | 6 | Serving + Chat | 8 | 3-4 days | Stage 5 |
| | | **TOTAL** | **59** | **~20-27 days** | |

### Parallelization Opportunities

- **Stages 3 + 5** can be built in parallel (CLI/hardware vs llama.cpp)
- **Stage 4 (backends)** and **Stage 5 (llama.cpp)** can be developed concurrently
- With 2 developers: Phase 1a + 1b achievable in ~3-4 weeks

---

## 11. References

| Document | Path | Contents |
|----------|------|----------|
| UX Analysis | `docs/plans/phase1-core-text-llamacpp/ux-analysis.md` | CLI flows, Rich output standards, error handling UX, accessibility, flag conventions, test suggestions |
| Technical Architecture | `docs/plans/phase1-core-text-llamacpp/tech-architecture.md` | Package structure, Pydantic models, backend interfaces, llama.cpp integration, data flow, implementation order, complexity estimates |
| Devil's Advocate | `docs/plans/phase1-core-text-llamacpp/devils-advocate.md` | Scope analysis (2-3x overscoped), 35 risks, security audit, scope reduction recommendations, alternative approaches, testing challenges |
| Design Document | `docs/ForgeML-Design-v2.md` | Full project vision, task taxonomy, CLI commands, config examples, library comparisons, roadmap |
| Current Source | `src/forgeml/cli.py`, `src/forgeml/__init__.py` | Existing skeleton (to be replaced) |
