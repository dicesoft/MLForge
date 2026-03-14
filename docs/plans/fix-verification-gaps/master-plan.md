# Master Plan: Fix Verification Gaps

**Date**: 2026-03-11
**Branch**: `feature/phase4-power-polish`
**Scope**: 4 bugs (F1-F4), 5 gaps (G2-G6) from verification report

---

## Context

The exhaustive verification report (159 items tested) found 4 bugs and 5 gaps in the ForgeML CLI. All fixes are backward compatible and range from small to medium complexity. Test baseline: 616 passed, 1 pre-existing failure unrelated to these issues.

## Root Cause Summary

| Bug | Root Cause | File:Line |
|-----|-----------|-----------|
| **F1** | `_check_gguf_model_name()` exists but called too late — inside `backend.train()` after dataset download. No early check in CLI layer. | `cli/train_llm.py:96-106` (missing check) |
| **F2** | `serve llamacpp` only checks `model_path.exists()`. No adapter/HF dir detection. `serve ollama` and `chat` both have this validation. | `cli/serve.py:51-54` (missing validation) |
| **F3** | `_build_command()` unconditionally prepends `forge` executable to every pipeline step command. No field to distinguish forge vs shell commands. | `pipeline/executor.py:50` (hardcoded prefix) |
| **F4** | `--model` uses `...` (required) in Typer. Typer validates before function body, so `--list-tasks` early-return is never reached without `--model`. | `cli/eval.py:19` (required param) |

---

## Phases

### Phase 1: Critical Bug Fixes + Regression Tests (4 tasks)

These are bugs with user-facing impact. F1 is high severity (wastes download time/bandwidth).

#### Task 1.1: F1 — Early GGUF model name rejection in `forge train llm`
- **File**: `src/forgeml/cli/train_llm.py`
- **Change**: Add `_check_gguf_model_name(cfg.model.name)` call right after `load_config()` (line ~97), before backend resolution and dataset download
- **Import**: `from forgeml.backends.base import _check_gguf_model_name, BackendError`
- **Exit code**: 2 (config error)
- **Keep**: Existing per-backend checks remain as defense-in-depth
- **Devil's advocate note**: Current check uses substring `"gguf" in model_name.lower()` which could false-positive on paths like `/data/gguf-experiments/llama/`. Consider improving regex to match word boundaries: `r'[-_/.]gguf\b'` (case-insensitive). However, the existing function already handles this adequately for HF repo names, which is the primary use case.
- **Complexity**: Small
- **Tests**: Config with GGUF model name exits code 2 before dataset download; valid model names pass through

#### Task 1.2: F2 — Model validation in `forge serve llamacpp`
- **File**: `src/forgeml/cli/serve.py`
- **Change**: After `model_path.exists()` check (line 52), add validation cascade matching `serve_ollama` pattern (lines 159-184):
  1. `is_dir()` + `adapter_config.json` → LoRA adapter error with merge instructions
  2. `is_dir()` + `config.json` → HF model error with convert instructions
  3. `is_dir()` (other) → generic "expected .gguf file" error
  4. `is_file()` + not `.gguf` → extension warning
- **Helpers**: Reuse `_is_lora_adapter_dir` / `_is_hf_model_dir` from `forgeml.llamacpp.ollama`
- **Exit code**: 6 (model file error)
- **Complexity**: Small
- **Tests**: Adapter dir, HF dir, non-GGUF file, valid GGUF all tested

#### Task 1.3: F3 — Pipeline runner shell command support
- **Files**: `src/forgeml/config/pipeline.py`, `src/forgeml/pipeline/executor.py`
- **Change 1**: Add `shell: bool = False` field to `PipelineStep` model (pipeline.py)
- **Change 2**: In `_build_command()` (executor.py:33-56), conditionally prepend forge:
  - `shell=False` (default): prepend forge executable (current behavior, backward compatible)
  - `shell=True`: use `shlex.split(step.command)` directly, NO `shell=True` in subprocess
- **Security**: `shlex.split()` + arg list subprocess is safe. Never use `shell=True` per CLAUDE.md.
- **Backward compat**: Default `False` means all existing pipeline configs work unchanged
- **Complexity**: Small-Medium
- **Tests**: forge command backward compat, shell command execution, variable substitution with shell commands, command injection safety

#### Task 1.4: F4 — `forge eval llm --list-tasks` without `--model`
- **File**: `src/forgeml/cli/eval.py`
- **Change**: Change `model` default from `...` to `None`, update type to `str | None`
- **Add**: Validation after `--list-tasks` block: `if not model: error(...); raise typer.Exit(2)`
- **Complexity**: Small
- **Tests**: `--list-tasks` works without `--model`; eval without `--model` or `--list-tasks` errors clearly

### Phase 2: Gap Fixes — Config & Init (3 tasks)

Lower severity gaps affecting config and project initialization.

#### Task 2.1: G6 — Add `enabled` field to `OptunaConfig`
- **File**: `src/forgeml/config/models.py` (add `enabled: bool = True` to `OptunaConfig`)
- **CLI files**: Update 5 train commands to check `cfg.optuna.enabled`:
  - `cli/train_llm.py:275`
  - `cli/train_audio.py:194`
  - `cli/train_multimodal.py:256`
  - `cli/train_ml.py:94,167`
  - `cli/train_vision.py:413`
- **Backward compat**: `enabled` defaults to `True`, so existing configs without it still work
- **Complexity**: Small
- **Tests**: Config with `enabled: true/false` validates; `enabled: false` skips search

#### Task 2.2: G3 — Always persist `pyproject.toml` after `forge init`
- **File**: `src/forgeml/venv/manager.py`
- **Change**: Move `_write_project_pyproject()` call before the `if is_uv_available()` branch (currently inside it at line 298)
- **Also**: Remove `if .exists()` guard in `cli/init_cmd.py:889-890` for consistent output
- **Devil's advocate note**: Consider omitting `[tool.uv]` section for pip-only users
- **Complexity**: Small
- **Tests**: Init with pip fallback creates pyproject.toml

#### Task 2.3: G2 — Verify tabular template CSV generation
- **Status**: Code already exists at `init_cmd.py:79-156,688-696`. May already work.
- **Action**: Verify that:
  1. `tabular/timeseries` template config references `./data/timeseries.csv` (not `./data/train.csv`)
  2. All 3 tabular templates' `dataset.path` matches the generated CSV filename
  3. `target_column` in templates matches CSV headers
- **Fix if needed**: Align template path references with generated filenames
- **Complexity**: Small (verification + possible one-line fix)
- **Tests**: Each tabular template generates CSV with matching path and columns

### Phase 3: Gap Fixes — Robustness (2 tasks)

Lowest severity improvements to error handling and backend config.

#### Task 3.1: G5 — Catch `GatedRepoError` directly
- **Files**: `src/forgeml/data/loader.py`, `src/forgeml/data/vision_loader.py`
- **Change**: Add lazy import of `huggingface_hub.errors.GatedRepoError` with `ImportError` fallback to `None`. In except blocks, check `isinstance(exc, GatedRepoError)` before falling back to string matching.
- **Keep**: String matching as fallback for older huggingface_hub versions
- **Complexity**: Small
- **Tests**: Mock `GatedRepoError` → friendly message; mock generic exception with "gated" → fallback works

#### Task 3.2: G4 — Warn when `backend_config` is unused
- **Approach**: Do NOT blindly add passthrough to all backends (security risk per devil's advocate). Instead:
  1. Add `supports_backend_config: ClassVar[bool] = False` to `BaseBackend`
  2. Set `True` in Axolotl and torchtune (already consume it)
  3. In `_train_utils.py` or the CLI layer, check: if `cfg.backend_config` is non-empty and backend doesn't support it, emit `warning()`
- **Complexity**: Medium
- **Tests**: TRL with backend_config → warning; Axolotl with backend_config → no warning

---

## Dependencies

```
Phase 1 (all independent, can parallelize):
  Task 1.1 (F1) ─┐
  Task 1.2 (F2) ─┤
  Task 1.3 (F3) ─┼─→ Phase 2 (all independent)
  Task 1.4 (F4) ─┘     Task 2.1 (G6) ─┐
                        Task 2.2 (G3) ─┼─→ Phase 3
                        Task 2.3 (G2) ─┘     Task 3.1 (G5)
                                             Task 3.2 (G4)
```

Tasks within each phase are independent and can be implemented in parallel. Phases are sequential only for review convenience — there are no hard code dependencies between phases.

---

## Test Plan

### Unit Tests (per fix)
| Fix | Test Description |
|-----|-----------------|
| F1 | `_check_gguf_model_name` with GGUF names → BackendError; valid names → pass |
| F2 | `serve_llamacpp` with adapter dir → exit 6; HF dir → exit 6; non-GGUF file → exit 6; valid GGUF → pass |
| F3 | `_build_command(shell=False)` prepends forge; `_build_command(shell=True)` runs direct; variable substitution safe |
| F4 | `eval llm --list-tasks` without `--model` → succeeds; `eval llm` without `--model` → error |
| G6 | `OptunaConfig(enabled=True)` validates; `OptunaConfig(enabled=False)` validates; `enabled: false` skips search |
| G3 | `setup_project()` always creates `pyproject.toml` |
| G2 | Tabular template CSV paths match config; CSV columns match target_column |
| G5 | `GatedRepoError` → friendly message; string fallback → works |
| G4 | Unused `backend_config` → warning; supported backend → no warning |

### Edge Case Tests (from devil's advocate)
| Fix | Edge Case |
|-----|----------|
| F1 | Local paths containing "gguf" substring should NOT be rejected |
| F1 | Model names with GGUF in org name (e.g., `gguf-tools/llama`) — evaluate heuristic |
| F3 | Command injection via `${var}` with malicious content — verify safe with shlex |
| F3 | Commands with quoted arguments — verify shlex.split handles correctly |
| F3 | Windows path handling in shell commands |
| G4 | `backend_config` with keys that override computed internal values — warn or reject |
| G6 | `optuna: { enabled: false }` with populated search_space — validates, search skipped |

### Integration Tests
| Fix | Test |
|-----|------|
| F3 | Pipeline with `shell: true` step runs a Python script successfully |
| G2 | `forge init --template tabular/classification --no-interactive` → train.csv exists and is valid |

---

## Risk Register

| # | Risk | Severity | Mitigation |
|---|------|----------|------------|
| 1 | **F1 false positives**: GGUF substring check rejects valid model names containing "gguf" | Medium | Improve regex to word-boundary match (`r'[-_/.]gguf\b'`); keep as warning in init, hard error in train |
| 2 | **F3 command injection**: Shell commands in pipeline with untrusted variable substitution | High | Use `shlex.split()` + arg list (never `shell=True`); document that `${var}` values are not sanitized |
| 3 | **G4 blind passthrough**: Adding `backend_config` to all backends could inject unsafe training args | Medium | Warn-only approach instead of passthrough; backends opt-in explicitly |
| 4 | **F3 backward compat**: Changing pipeline command handling could break existing configs | Low | Default `shell: False` preserves current behavior exactly |
| 5 | **G6 consumer update**: Adding `enabled` field without updating all 5 train CLI files would have no effect | Low | Update all consumers in same PR; add test verifying `enabled: false` skips search |

---

## References

- [UX Analysis](./ux-analysis.md) — User journey impact, error message patterns, ideal UX per fix
- [Technical Architecture](./tech-architecture.md) — File paths, line numbers, code changes, complexity estimates
- [Devil's Advocate Review](./devils-advocate.md) — Edge cases, false positives, security risks, alternative approaches
- [Debug Analysis](./debug-analysis.md) — Root cause traces, code path analysis, reproduction evidence
- [Verification Checklist](../../testing/verification-checklist.md) — 190-item QA checklist
- [Verification Report](../../testing/verification-report.md) — Full test report with evidence

### Key Source Files
- `src/forgeml/backends/base.py:122-142` — `_check_gguf_model_name()`
- `src/forgeml/cli/train_llm.py` — LLM training CLI entry point
- `src/forgeml/cli/serve.py:18-78` — `serve_llamacpp()`
- `src/forgeml/cli/serve.py:153-184` — `serve_ollama()` (reference validation)
- `src/forgeml/cli/chat.py:48-71` — Chat model validation (reference)
- `src/forgeml/pipeline/executor.py:33-56` — `_build_command()`
- `src/forgeml/config/pipeline.py:8-19` — `PipelineStep` model
- `src/forgeml/cli/eval.py:17-83` — `eval_llm()` command
- `src/forgeml/config/models.py:414-463` — `OptunaConfig`
- `src/forgeml/venv/manager.py:296-300` — `setup_project()` pyproject.toml
- `src/forgeml/data/loader.py:211` — Gated repo string matching
