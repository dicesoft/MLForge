# Master Plan: Agent-Friendly CLI Improvements

## Context

**Goal**: Make ForgeML's CLI equally usable by humans (Rich formatting, interactive prompts) and AI agents (structured JSON, non-blocking execution, programmatic config).

**Scope**: 11 improvements across 3 priority tiers (P0/P1/P2), implementing 5 MUST-HAVEs first, then 4 NICE-TO-HAVEs, deferring 2 for reassessment.

**Current state**: Only `forge hardware --json` supports machine-readable output. 15+ interactive prompt sites block agents. No programmatic config overrides. No structured error output. No result files.

---

## Phases

### Phase 1: Foundation Flags (P0)
**Goal**: Unblock agent automation with global `--non-interactive` and `--json` flags.

| # | Task | Complexity | Files | Details |
|---|------|-----------|-------|---------|
| 1.1 | Add `non_interactive` global to `callbacks.py` + callback | S | 1 | Same pattern as `verbosity`/`quiet` |
| 1.2 | Add `--non-interactive` / `--batch` to root `app.callback()` | S | 1 | Eager callback, implies `--yes` |
| 1.3 | Audit and wrap all prompt sites (15+) | M | 8 | `train_llm`, `train_vision`, `train_audio`, `train_ml`, `train_multimodal`, `init_cmd`, `config_cmd`, `data` — replace `typer.confirm()`/`beaupy.select()` with non-interactive-aware wrappers |
| 1.4 | `forge config` non-interactive guard | S | 1 | Error with "use --set" suggestion |
| 1.5 | Auto-detect `CI=true` env var | S | 1 | Auto-enable non-interactive in CI |
| 1.6 | Add `json_mode` global to `callbacks.py` + callback | S | 1 | Same pattern |
| 1.7 | Add `--json` to root `app.callback()` | S | 1 | Eager callback |
| 1.8 | Add `json_output()` helper to `console.py` | S | 1 | Centralized JSON serializer with `default=str` |
| 1.9 | Suppress Rich output when `json_mode=True` | M | 1 | Modify `success()`, `error()`, `warning()`, `info()` |
| 1.10 | Migrate `forge hardware --json` to global flag | S | 1 | Remove local `--json`, use `callbacks.json_mode` |
| 1.11 | Add JSON output to `train` commands (5) | M | 5 | Emit `{"status":"success","model_path":...,"metrics":...}` |
| 1.12 | Add JSON output to `eval` command | S | 1 | Emit metrics dict |
| 1.13 | Add JSON output to `plugin list` | S | 1 | Emit plugin list |
| 1.14 | Add `reset_cli_state` test fixture | S | 1 | Reset module globals between tests |
| 1.15 | Tests for Phase 1 | M | 2 | `test_json_output.py`, `test_non_interactive.py` |

**Total**: ~15 tasks, ~26 file modifications, 0 new files

**Dependencies**: None (foundation phase)

---

### Phase 2: Config Power Tools (P0/P1)
**Goal**: Enable programmatic config manipulation without file I/O.

| # | Task | Complexity | Files | Details |
|---|------|-----------|-------|---------|
| 2.1 | Implement `parse_set_overrides()` in `config/loader.py` | M | 1 | Dot-notation parser + `_coerce_value()` (int/float/bool/list/string — no YAML parsing) + `_set_nested()` |
| 2.2 | Add `--set` / `-s` to train commands (5) | S | 5 | Repeatable `List[str]` option, wire into `load_config(overrides=...)` |
| 2.3 | Add `--set` to eval/predict commands | S | 2 | Same pattern |
| 2.4 | Structured error handler `_error_handler.py` | M | 1 | `@handle_errors` decorator: catches `ForgeError` subclasses, emits JSON to stderr when `json_mode` |
| 2.5 | Add `to_dict()` to `ForgeError` base class | S | 1 | `{"error":true,"code":N,"type":"...","message":"..."}` |
| 2.6 | Apply `@handle_errors` to all command handlers | S | 10+ | Decorator on train/eval/predict/convert/data commands |
| 2.7 | `train_result.json` — add `save_json()` to `TrainResult` | S | 1 | Atomic write (temp + `os.replace()`), includes `timestamp`, `config_hash` |
| 2.8 | Write `train_result.json` in CLI layer after training | S | 5 | All 5 train commands call `result.save_json(cfg.output.dir)` |
| 2.9 | Tests for Phase 2 | M | 3 | `test_set_overrides.py`, `test_error_handler.py`, `test_train_result.py` |

**Total**: ~9 tasks, ~29 file modifications, 1 new file (`_error_handler.py`)

**Dependencies**: Phase 1 (needs `json_mode` for structured errors)

---

### Phase 3: Schema & Progress (P1)
**Goal**: Agent config generation and clean piped output.

| # | Task | Complexity | Files | Details |
|---|------|-----------|-------|---------|
| 3.1 | Convert `config_cmd.py` to Typer sub-app | M | 2 | `invoke_without_command=True` preserves backward compat; update `app.py` registration |
| 3.2 | `forge config validate` subcommand | S | 1 | `load_config()` + report errors (Rich or JSON) |
| 3.3 | `forge config schema` subcommand | S | 1 | `ForgeConfig.model_json_schema()` with `--section` filter and `$schema_version` field |
| 3.4 | Section-to-model mapping | S | 1 | `_SECTION_TO_MODEL` dict for 17 config sections |
| 3.5 | JSONL progress in `TrainingProgressDisplay` | M | 1 | Detect `json_mode or not isatty()`, emit `{"event":"train_step",...}` to stderr |
| 3.6 | Rate-limit JSONL output | S | 0 | Max 1 line/second to avoid performance impact |
| 3.7 | Stdin config support (`--config -`) | S | 1 | Branch in `load_config()`: `if path == "-": sys.stdin.read()` |
| 3.8 | Auto-enable `--non-interactive` with `--config -` | S | 1 | Stdin consumed = can't prompt |
| 3.9 | Drop `--config-format` flag | — | 0 | YAML parser handles JSON natively — one less flag |
| 3.10 | Tests for Phase 3 | M | 3 | `test_config_schema.py`, `test_jsonl_progress.py`, `test_stdin_config.py` |

**Total**: ~10 tasks, ~11 file modifications, 0 new files

**Dependencies**: Phase 1 (needs `json_mode`), Phase 2 (structured errors for validate)

---

### Phase 4: Project Intelligence (P2)
**Goal**: Project-level introspection for agents.

| # | Task | Complexity | Files | Details |
|---|------|-----------|-------|---------|
| 4.1 | `forge status` command — new file | M | 1 | Config validity, last run (from `train_result.json`), available models, GPU state |
| 4.2 | Rich table output for `forge status` | S | 0 | Compact panel for humans |
| 4.3 | JSON output for `forge status` | S | 0 | Via global `--json` flag |
| 4.4 | Register `status` in `app.py` | S | 1 | `app.add_typer(status_app)` |
| 4.5 | `--run-id` on train commands (naming only) | S | 5 | Override `uuid.uuid4().hex[:8]` with user-provided ID; validate alphanumeric + hyphens, max 64 chars |
| 4.6 | Tests for Phase 4 | S | 2 | `test_status.py`, `test_run_id.py` |

**Total**: ~6 tasks, ~9 file modifications, 1 new file (`status.py`)

**Dependencies**: Phase 2 (needs `train_result.json`)

---

### Deferred (reassess after Phase 4)

| # | Improvement | Reason |
|---|------------|--------|
| 9b | `--resume-if-exists` (caching + checkpoint resume) | High complexity, not all backends support checkpoints, needs lock file design |
| 11 | `forge meta` command | Typer introspection is fragile (undocumented API), agents can parse `--help`, reassess when MCP integration needs clarify |

---

## Dependencies

```
Phase 1 (Foundation)
  │
  ├──► Phase 2 (Config Power Tools)
  │       │
  │       ├──► Phase 3 (Schema & Progress)
  │       │
  │       └──► Phase 4 (Project Intelligence)
  │
  └──► Phase 3 also depends on Phase 1 directly
```

Within phases, tasks are mostly independent and can be parallelized. Key sequencing:
- 1.1–1.5 (`--non-interactive`) can proceed in parallel with 1.6–1.13 (`--json`)
- 2.1–2.3 (`--set`) are independent of 2.4–2.6 (structured errors) and 2.7–2.8 (`train_result.json`)
- 3.1–3.4 (config schema) are independent of 3.5–3.6 (JSONL progress) and 3.7–3.8 (stdin)

---

## Test Plan

### Unit Tests (per phase)

| Test File | Coverage |
|-----------|----------|
| `tests/unit/cli/test_json_output.py` | `json_output()`, `json_callback()`, Rich suppression |
| `tests/unit/cli/test_non_interactive.py` | Callback state, prompt wrapper, CI detection |
| `tests/unit/cli/test_set_overrides.py` | `parse_set_overrides()`, `_coerce_value()`, `_set_nested()`, edge cases |
| `tests/unit/cli/test_error_handler.py` | `@handle_errors` decorator, error serialization, ForgeError.to_dict() |
| `tests/unit/cli/test_train_result.py` | `TrainResult.to_dict()`, `save_json()`, atomic write |
| `tests/unit/cli/test_config_schema.py` | JSON Schema export, section filtering, schema version |
| `tests/unit/cli/test_jsonl_progress.py` | JSONL event emission, rate limiting, TTY detection |
| `tests/unit/cli/test_stdin_config.py` | Stdin reading, JSON parsing, EOF handling |
| `tests/unit/cli/test_status.py` | Status data collection, missing forge.yaml handling |

### Integration Tests

| Test File | Coverage |
|-----------|----------|
| `tests/integration/cli/test_json_e2e.py` | `forge --json hardware` produces parseable JSON |
| `tests/integration/cli/test_non_interactive_e2e.py` | `forge --non-interactive init --template text/chat` completes |
| `tests/integration/cli/test_set_e2e.py` | `--set training.epochs=1` applied to loaded config |
| `tests/integration/cli/test_agent_workflow.py` | Full agent pipeline: init → train → eval with `--json --non-interactive --set` |

### Test Fixtures

```python
@pytest.fixture
def reset_cli_state():
    """Reset global CLI state between tests."""
    from forgeml.cli import callbacks
    callbacks.json_mode = False
    callbacks.non_interactive = False
    callbacks.verbosity = 0
    callbacks.quiet = False
    yield
    callbacks.json_mode = False
    callbacks.non_interactive = False
```

---

## Risk Register

| # | Risk | Severity | Likelihood | Mitigation |
|---|------|----------|-----------|------------|
| R1 | **Missing prompt site** — one unguarded `typer.confirm()` or `beaupy.select()` hangs agents | High | High | Audit all 15+ call sites; grep for `typer.confirm`, `typer.prompt`, `beaupy.select`, `beaupy.confirm`; add CI test that runs with `--non-interactive` |
| R2 | **Unserializable training metrics** — numpy arrays, tensors, or custom objects from 22 backends crash `json.dumps()` | Medium | Medium | Use `default=str` in serializer; add `_serialization_warnings` field for fallback conversions |
| R3 | **Schema instability** — Pydantic model changes break agent integrations silently | Medium | High | Add `_version` field to all JSON output; document stable vs experimental fields |
| R4 | **`--json` + streaming commands** — undefined behavior for `forge chat`, `forge serve` | Medium | Low | Exclude `chat`, `serve`, `tensorboard` from `--json` scope; error if combined |
| R5 | **`--set` type coercion ambiguity** — `--set value=01` parsed as int 1, user meant string "01" | Low | Medium | Document coercion rules; provide `--set key:str=01` escape syntax if needed later |
| R6 | **`train_result.json` partial write on crash** — corrupted file misleads agents | Medium | Low | Atomic write via temp file + `os.replace()` |
| R7 | **`--run-id` path traversal** — `--run-id ../../etc/passwd` used in directory names | High | Low | Validate alphanumeric + hyphens only, max 64 chars |
| R8 | **`forge config` → sub-app migration** — backward compatibility break | Medium | Low | Use `invoke_without_command=True` so `forge config` still launches TUI editor |
| R9 | **Windows stdin pipe semantics** — different EOF handling than Unix | Low | Medium | Test on Windows specifically; use `sys.stdin.read()` with timeout |
| R10 | **JSON output information disclosure** — configs may contain API tokens | Medium | Low | Never include raw config in JSON output; only emit derived values |

---

## References

### Analysis Files
- [UX Analysis](./ux-analysis.md) — Interaction flows, flag conflicts, help text, progressive disclosure
- [Technical Architecture](./tech-architecture.md) — File-level implementation details, code patterns, dependency graph
- [Devil's Advocate Review](./devils-advocate.md) — Edge cases, security risks, priority ratings, alternative approaches

### Key Source Files
- `src/forgeml/cli/app.py` — Root Typer app, global callback
- `src/forgeml/cli/callbacks.py` — Module-level globals (`verbosity`, `quiet`)
- `src/forgeml/cli/console.py` — Rich console helpers, `TrainingProgressDisplay`
- `src/forgeml/cli/hardware.py` — Existing `--json` reference implementation
- `src/forgeml/config/loader.py` — `load_config()` with existing `overrides` parameter
- `src/forgeml/config/models.py` — Pydantic v2 models (JSON Schema source)
- `src/forgeml/backends/result.py` — `TrainResult` dataclass
- `src/forgeml/exceptions.py` — `ForgeError` hierarchy with exit codes
- `src/forgeml/cli/init_cmd.py` — Interactive prompts (15+ sites)
- `src/forgeml/cli/config_cmd.py` — TUI config editor (beaupy)

### Proposal Document
- [Agent-Friendly CLI Improvements](../../agent-friendly-cli.md) — Original 11-improvement proposal
