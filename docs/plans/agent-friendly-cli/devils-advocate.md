# Devil's Advocate Review: Agent-Friendly CLI Improvements

## Executive Summary

The 11 proposed improvements are well-motivated and the implementation plan is sound overall. However, several proposals carry hidden complexity, security risks, or scope creep that could derail the project if not addressed upfront. This review identifies the critical risks per improvement and rates each one.

**Key themes across all improvements:**
- The codebase is heavily Rich-dependent (console singleton, `TrainingProgressDisplay`, all output helpers). Retrofitting `--json` requires touching every output path.
- `ForgeConfig` uses `extra="forbid"` on most models, which is good for validation but means schema changes are breaking changes for agents.
- The existing `--yes` flag on individual commands and `--no-interactive` on `forge init` are inconsistent -- a global solution needs to unify these without breaking existing behavior.
- There are no existing tests for JSON output besides `forge hardware --json`. Test coverage for agent-facing features is zero.

---

## Per-Improvement Analysis

### 1. Global `--json` flag

**Rating: MUST-HAVE**

**Edge Cases & Risks:**

- **`--json` + `--verbose`/`--quiet` conflict**: The plan doesn't address what happens when `--json` is combined with `--verbose` (which increases Rich output) or `--quiet` (which suppresses it). Recommendation: `--json` should implicitly suppress all Rich output. `--verbose` in JSON mode should add extra fields to the JSON, not print Rich text. `--quiet` + `--json` is redundant but harmless.

- **Commands with streaming output**: `forge chat`, `forge serve`, `forge tensorboard` produce long-running or interactive output. What does `--json` mean for `forge chat`? JSONL per message? This needs scoping. Recommendation: exclude `chat`, `serve`, and `tensorboard` from `--json` support initially -- they're inherently interactive.

- **Unserializable objects**: If a backend returns metrics containing numpy arrays, tensors, or custom objects, `json.dumps()` will crash. The `_hardware_to_dict()` pattern in `hardware.py` manually converts -- but training results may contain arbitrary types from 22 different backends. Recommendation: Use a safe serializer wrapper that converts unknown types to strings, with a `"_serialization_warnings"` field.

- **Partial output on crash**: If `--json` mode crashes mid-execution, the agent gets no JSON at all -- just a Python traceback. The plan mentions structured errors (improvement #5) but doesn't address crashes outside the error handler (e.g., segfault in native code, OOM kill). Recommendation: Write JSON to stderr on crash as a best-effort fallback. Consider always writing to a file (`--json-output <path>`) as an alternative.

- **Backward compatibility**: Adding `--json` to the root callback changes the signature of `main()` in `app.py`. The `json` parameter name could conflict with the `json` stdlib module import (as seen in `hardware.py` which aliases it as `json_lib`). Recommendation: Use `json_output` as the internal variable name.

- **Testing burden**: Every command that supports `--json` needs at minimum: (1) test that JSON is valid, (2) test that expected fields are present, (3) test that Rich output is suppressed. With 10+ commands, this is 30+ new tests minimum.

**Mitigations:**
- Start with `train`, `eval`, `hardware`, `plugin list` only. Defer `predict`, `data`, `convert`.
- Create a `json_response(data: dict, status: str = "success")` helper in `console.py` that handles serialization safely.
- `--json` should set a module-level flag (same pattern as `verbosity` in `callbacks.py`) that all output helpers check.

---

### 2. `--set key=value` config overrides

**Rating: MUST-HAVE**

**Edge Cases & Risks:**

- **YAML injection via `--set`**: The value in `--set training.epochs=1` needs type coercion. If values are parsed through `yaml.safe_load()` for type inference (common pattern), then `--set key="!!python/object:..."` could be dangerous even with safe_load (safe_load blocks this, but it's worth noting). More practically, `--set key=true` should produce a boolean, not a string. Recommendation: Use a simple type inference function (try int, try float, try bool literal, fallback to string) rather than YAML parsing.

- **Array/list values**: How do you set `--set lora.target_modules=[q_proj,v_proj]`? The plan says "parse into nested dict" but doesn't address non-scalar values. Recommendation: Support comma-separated for lists (`--set lora.target_modules=q_proj,v_proj`) and document that complex structures should use `--config`.

- **Dotted keys with periods in actual key names**: `backend_config` is a `dict[str, Any]` passthrough. What if someone does `--set backend_config.rope_scaling.type=dynamic`? The nesting is ambiguous if a key itself contains a period. Recommendation: Use `__` as the nesting separator (like Django) or stick with `.` but document the limitation.

- **Interaction with `extra="forbid"`**: If `--set` adds a key that doesn't exist in the Pydantic model, validation will fail because most models use `extra="forbid"`. This is actually correct behavior, but the error message should be clear (e.g., "unknown field 'trainng.epochs' -- did you mean 'training.epochs'?").

- **`--set` + `--config -` conflict**: If stdin config sets `training.epochs=5` and `--set training.epochs=1`, which wins? The plan says CLI overrides win, but this needs to be explicit and tested.

- **`load_config()` already has `overrides` parameter**: The infrastructure exists. The main work is parsing the `--set` strings into a nested dict. This is lower risk than it appears.

**Mitigations:**
- Write a `parse_overrides(pairs: list[str]) -> dict` function with clear type inference rules.
- Add a `--set` option to `train_llm`, `train_vision`, `train_audio`, `train_ml`, `train_multimodal`, `eval`, `predict` commands.
- Unit test the parser extensively with edge cases (empty values, equals in values, nested paths).

---

### 3. Global `--non-interactive` / `--batch` flag

**Rating: MUST-HAVE**

**Edge Cases & Risks:**

- **Existing `--yes` and `--no-interactive` flags**: `train_llm` already has `--yes`. `forge init` already has `--no-interactive`. A global `--non-interactive` must unify these. If both `--non-interactive` and `--yes` are specified, that's fine (redundant). But what if `--non-interactive` is passed to `forge config` which is inherently interactive (uses beaupy TUI)? Recommendation: `forge config` with `--non-interactive` should fail with a clear error: "config editing requires an interactive terminal. Use --set for non-interactive config changes."

- **beaupy dependency**: `forge init` and `forge config` use `beaupy.select()` which is a TUI widget. In non-interactive mode, all beaupy calls must be bypassed with defaults. Currently `forge init` handles this via `no_interactive` but `forge config` does not handle it at all -- it will crash if stdin is not a TTY.

- **TTY detection**: Agents often run in pseudo-TTYs that report `isatty() = True`. Relying on TTY detection alone is insufficient -- the explicit flag is needed. But we should also auto-detect: if `stdin.isatty()` is False, default to non-interactive mode.

- **Prompts we don't know about**: `typer.prompt()` and `typer.confirm()` are used throughout the codebase (at least 15 call sites across `init_cmd.py`, `config_cmd.py`, `train_llm.py`, `publish.py`). Every single one must be audited and wrapped. Missing even one will hang the agent.

**Mitigations:**
- Audit every `typer.confirm()`, `typer.prompt()`, and `beaupy.select()` call site.
- Create a wrapper: `def confirm_or_default(msg, default, non_interactive)` that returns the default in batch mode.
- Set a module-level `non_interactive: bool` in `callbacks.py` (same pattern as `verbosity`).
- Auto-set `non_interactive = True` when `not sys.stdin.isatty()`.

---

### 4. Stdin config support (`--config -`)

**Rating: NICE-TO-HAVE**

**Edge Cases & Risks:**

- **Stdin already consumed**: If the agent pipes config via stdin AND the command later calls `typer.confirm()`, stdin is already consumed. The confirm will get garbage or EOF. Recommendation: When `--config -` is used, automatically enable `--non-interactive` mode.

- **Binary data**: If an agent accidentally pipes binary data (e.g., a model file), `yaml.safe_load()` on binary will either produce garbage or crash. Recommendation: Catch encoding errors gracefully.

- **EOF timing with pipes**: On Windows (the current platform), pipe semantics differ from Unix. `sys.stdin.read()` may block differently. Recommendation: Set a timeout or read with `select()` on Unix, and test on Windows specifically.

- **`--config-format json|yaml`**: This adds another flag to maintain. YAML is a superset of JSON, so `yaml.safe_load()` will parse valid JSON anyway. Recommendation: Drop `--config-format` -- just use `yaml.safe_load()` which handles both.

- **`load_config()` path validation**: The current `load_config()` checks `config_path.exists()` and `config_path.is_file()`. These will fail for `"-"`. The function needs a special case: `if path == "-": raw_text = sys.stdin.read()` before the path checks.

- **Testing**: Hard to test stdin in pytest without subprocess spawning. Adds complexity.

**Mitigations:**
- Implement as a simple `if path == "-": raw_text = sys.stdin.read()` branch in `load_config()`.
- Drop `--config-format` flag (YAML parser handles JSON).
- Force `--non-interactive` when `--config -` is used.
- Defer to P1 -- agents can write temp files as a workaround.

---

### 5. Structured error output

**Rating: MUST-HAVE**

**Edge Cases & Risks:**

- **Exception hierarchy is clean**: The existing `ForgeError` hierarchy with distinct `exit_code` values (2-15) is excellent. The structured error output can directly use `type(exc).__name__` and `exc.exit_code`. Low risk.

- **Unhandled exceptions**: Not all errors go through the `ForgeError` hierarchy. Raw `Exception`, `KeyboardInterrupt`, `MemoryError`, etc. need a catch-all. Recommendation: Wrap the entire CLI entry point in a try/except that emits JSON errors when `--json` is active.

- **Error in error handler**: If JSON serialization of the error itself fails (e.g., exception message contains non-UTF8 bytes), we get a double fault. Recommendation: Use a minimal, hardcoded JSON template with string escaping as the fallback.

- **Pydantic ValidationError**: `ConfigError` wraps Pydantic errors but loses the structured field information. The plan suggests including `"field"` in the error JSON. This requires modifying `ConfigError` to preserve the Pydantic error list, or catching `ValidationError` separately.

- **Mixed output**: If training starts (emitting Rich output) and then fails, the agent gets Rich garbage followed by JSON error. Recommendation: When `--json` is active, buffer all output and only emit JSON at the end. This conflicts with improvement #6 (JSONL progress) -- they need to be designed together.

**Mitigations:**
- Add a `to_dict()` method to `ForgeError` base class.
- Wrap the CLI entry in `app.py` with a JSON error handler.
- For `ConfigError`, preserve the Pydantic error details as a list.

---

### 6. Non-TTY progress (JSONL)

**Rating: NICE-TO-HAVE**

**Edge Cases & Risks:**

- **JSONL + final JSON conflict**: If `--json` produces a final JSON object AND JSONL progress lines during training, the output is not valid JSON -- it's a mix. Agents need to know: parse each line separately. Recommendation: Use JSONL exclusively when `--json` is active on streaming commands. The final result is the last line.

- **TrainingProgressDisplay modification**: The current `TrainingProgressDisplay` in `console.py` uses `Rich.Live` which writes to the console singleton. Adding JSONL output requires either: (a) replacing the display entirely in non-TTY mode, or (b) adding a parallel JSONL emitter. Option (b) is safer -- don't modify the existing display, add a new one.

- **Callback integration**: Training progress comes through backend callbacks. The `HardwareMonitorCallback` and `TensorBoardCallback` are already in the callback list. Adding a JSONL callback is clean. But each of the 22 backends must actually call the callbacks -- if any skip them, JSONL progress is incomplete.

- **Performance**: JSONL on every step (potentially thousands) could slow training if stdout is a slow pipe. Recommendation: Rate-limit to at most 1 JSONL line per second, or every N steps.

- **Partial line on crash**: If the process dies mid-write, the agent gets a truncated JSON line. Recommendation: Flush after every JSONL line (`sys.stdout.flush()`).

**Mitigations:**
- Implement as a new `JSONLProgressCallback` in the callback system.
- Rate-limit output to avoid performance impact.
- Flush after every line.
- Defer to after `--json` and structured errors are implemented.

---

### 7. `forge config schema` subcommand

**Rating: NICE-TO-HAVE**

**Edge Cases & Risks:**

- **Schema stability**: Pydantic v2 `.model_json_schema()` generates schemas from the model definition. Any change to `ForgeConfig` (adding a field, changing a type, renaming) changes the schema. Agents that cache the schema will break. Recommendation: Version the schema output (`"$schema_version": "1.0"`) and document stability guarantees.

- **Schema size**: `ForgeConfig` has 17+ nested models. The full JSON schema will be large (potentially thousands of lines). Agents may not need the full schema. The `--section` flag helps but adds complexity.

- **`extra="forbid"` vs `extra="allow"`**: `DatasetConfig` uses `extra="allow"` which means its schema has `additionalProperties: true`. This is correct but may confuse agents into thinking they can add arbitrary fields elsewhere.

- **`backend_config` is `dict[str, Any]`**: This produces a schema of `{"type": "object"}` with no constraints -- not very useful for agents. Recommendation: Document this explicitly in the schema output.

- **`forge config validate`**: This is just `load_config()` with error reporting. Low complexity, high value. Could be implemented first as a quick win.

**Mitigations:**
- Add `$schema_version` field.
- Implement `forge config validate` first (simpler, higher immediate value).
- Document that `backend_config` and `DatasetConfig` have flexible schemas.

---

### 8. Machine-readable `train_result.json`

**Rating: MUST-HAVE**

**Edge Cases & Risks:**

- **Partial writes on crash**: If training crashes during `json.dump()`, the file is corrupted. If training crashes before writing, the file doesn't exist. Recommendation: Write to a temp file first, then atomically rename. On Windows, `os.replace()` is atomic within the same filesystem.

- **Race conditions with parallel runs**: If two training runs write to the same output dir (unlikely but possible with misconfigured `--run-id`), they'll clobber each other's `train_result.json`. Recommendation: Include `run_id` in the filename: `train_result_{run_id}.json`.

- **Disk full**: `json.dump()` to a full disk will raise `OSError`. Training succeeded but the result file is missing. Recommendation: Catch and warn, don't fail the entire run.

- **TrainResult already exists**: The `TrainResult` dataclass in `result.py` has all the right fields (`model_path`, `metrics`, `run_id`, `duration_seconds`, etc.). Writing it as JSON is straightforward. The missing fields are `config_hash` and `timestamp` from the plan -- these need to be added.

- **Where to write**: The plan says "output dir". The output dir is `cfg.output.dir`. After training, `result.model_path` points to a subdirectory. Writing to `result.model_path / "train_result.json"` is more discoverable. Recommendation: Write to `output_dir / run_id / train_result.json`.

- **22 backends**: Every backend's `train()` method returns `TrainResult`. The JSON writing should happen in the CLI layer (after `backend.train()` returns), not in each backend. This is the right approach -- single point of implementation.

**Mitigations:**
- Write in CLI layer after `backend.train()` returns (single implementation point).
- Use atomic write (temp file + rename).
- Add `timestamp` and `config_hash` to `TrainResult` or compute at write time.
- Catch write errors gracefully.

---

### 9. Idempotent runs with `--run-id`

**Rating: DEFER**

**Edge Cases & Risks:**

- **Path traversal**: `--run-id ../../etc/passwd` used as a directory name is a path traversal attack. Recommendation: Validate that `run_id` is alphanumeric + hyphens only. Reject slashes, dots, etc.

- **"Already completed" detection**: How do we know a run completed? Check for `train_result.json` existence? What if the file exists but training was partial (crash after writing partial results)? Recommendation: Include a `"completed": true` field in `train_result.json` that's only set on success.

- **Resume semantics**: "Resume from checkpoint" requires the backend to support it. Not all 22 backends support checkpointing. Unsloth and TRL do, but sklearn/catboost/prophet do not. Recommendation: Resume is best-effort -- if no checkpoint exists, start fresh with a warning.

- **Stale run detection**: If a run started but is still in progress (on another machine or in a zombie process), `--resume-if-exists` could try to resume a locked checkpoint. Recommendation: Use a lock file or PID file.

- **Run ID currently exists**: `train_llm.py` already generates `run_id = uuid.uuid4().hex[:8]`. `--run-id` would override this. The existing `run_id` is used in `show_training_summary()` and passed to `backend.train()`. Integration is straightforward but needs to be done in all 5 train commands.

- **Complexity**: This feature combines three separate concerns: (1) user-specified run IDs, (2) result caching, (3) checkpoint resume. Each is valuable alone but combining them into one flag is complex. Recommendation: Start with just `--run-id` (user-specified ID), defer caching and resume.

**Mitigations:**
- Validate run_id format (alphanumeric + hyphens, max 64 chars).
- Start with just `--run-id` for naming, defer `--resume-if-exists`.
- Implement result caching after `train_result.json` is in place.

---

### 10. `forge status --json` command

**Rating: NICE-TO-HAVE**

**Edge Cases & Risks:**

- **"Last run" detection**: Requires scanning the output directory for `train_result.json` files. The `find_latest_model_dir()` function in `_helpers.py` already does something similar (finds latest `final/config.json`). This can be extended. But if the user changes `output.dir` between runs, the scan misses old runs.

- **"Config valid" check**: Running Pydantic validation on load is fast, but if the config references a model that requires network access to validate, this could be slow. Recommendation: Validate syntax only, not semantics.

- **"Available models"**: Scanning the filesystem for model directories could be slow on network drives. Recommendation: Only scan the default output dir, with a `--output-dir` override.

- **Scope creep**: This is essentially a dashboard command. It could grow unboundedly (add DVC status, GPU utilization history, etc.). Recommendation: Keep it minimal -- config valid + last run + GPU state.

**Mitigations:**
- Keep scope minimal.
- Reuse `find_latest_model_dir()` for model discovery.
- Add timeout for filesystem scanning.

---

### 11. `forge meta` command

**Rating: DEFER**

**Edge Cases & Risks:**

- **Typer introspection is fragile**: Typer's internal API for walking the command tree is not stable. The `app.registered_commands` and `app.registered_groups` attributes exist but are undocumented. Breaking changes between Typer versions could silently break `forge meta`.

- **Dynamic command registration**: Commands are registered in `create_app()`. The meta command would need to be called after `create_app()` completes. This is the normal flow, but it's worth noting.

- **Schema size**: With 10+ command groups and 30+ subcommands, the meta output will be large. Agents probably only need a subset. Recommendation: Support `forge meta train` for a specific command group.

- **Maintenance burden**: Every new command, option, or flag must be reflected in meta output. If meta introspects Typer automatically, this is free. If it's hand-maintained, it will drift.

- **Alternative**: Typer already generates `--help` output. Many agents can parse `--help` text. A simpler alternative is `forge --help --json` which just structures the help output. Or rely on MCP tool definitions (which are maintained separately).

**Mitigations:**
- Use Typer introspection (automatic, not hand-maintained).
- Defer until the MCP integration needs are clearer.
- Consider if `--help` output is sufficient for agents.

---

## Cross-Cutting Concerns

### Flag Interaction Matrix

| Combination | Behavior | Risk |
|---|---|---|
| `--json` + `--verbose` | JSON with extra fields, no Rich | Low |
| `--json` + `--quiet` | Same as `--json` alone | None |
| `--json` + `--no-color` | Redundant, both suppress Rich | None |
| `--json` + `--non-interactive` | Expected combo for agents | None |
| `--non-interactive` + `forge config` | Should error clearly | Medium |
| `--set` + `--config -` | Both apply, `--set` wins | Low (document priority) |
| `--json` + `forge chat` | Undefined -- exclude from scope | Medium |
| `--json` + `forge serve` | Undefined -- exclude from scope | Medium |

### Security Review

1. **`--set` YAML injection**: Low risk if using simple type inference instead of `yaml.safe_load()` for values.
2. **`--run-id` path traversal**: Medium risk. Must validate format.
3. **`--config -` stdin injection**: Low risk. `yaml.safe_load()` is safe. But ensure the loaded config goes through the same Pydantic validation.
4. **JSON output information disclosure**: Training configs may contain API tokens or paths. Ensure `--json` output doesn't include raw config values unless explicitly requested.

### Schema Stability / Versioning

Agent integrations will break if JSON output schema changes. Recommendations:
- Add a `"_version": 1` field to all JSON output.
- Document which fields are stable vs experimental.
- Consider a `FORGEML_JSON_SCHEMA_VERSION` environment variable for agents to pin.

### Windows Considerations

The current platform is Windows 11. Specific concerns:
- `os.replace()` for atomic writes works on Windows but has NTFS-specific edge cases.
- stdin pipe handling differs from Unix (no `select()`, different EOF semantics).
- Path separators in JSON output should use forward slashes for consistency.

---

## Priority Ratings Summary

| # | Improvement | Rating | Effort | Notes |
|---|---|---|---|---|
| 1 | Global `--json` flag | **MUST-HAVE** | Medium | Foundation for everything else |
| 2 | `--set key=value` | **MUST-HAVE** | Low | Infrastructure exists in `load_config()` |
| 3 | `--non-interactive` | **MUST-HAVE** | Medium | Must audit all prompt call sites |
| 4 | `--config -` stdin | NICE-TO-HAVE | Low | Agents can use temp files as workaround |
| 5 | Structured errors | **MUST-HAVE** | Low | Clean exception hierarchy makes this easy |
| 6 | JSONL progress | NICE-TO-HAVE | Medium | Depends on #1, callback system helps |
| 7 | `forge config schema` | NICE-TO-HAVE | Low | `validate` subcommand is a quick win |
| 8 | `train_result.json` | **MUST-HAVE** | Low | `TrainResult` dataclass is ready |
| 9 | `--run-id` | DEFER | High | Split into phases; just naming first |
| 10 | `forge status --json` | NICE-TO-HAVE | Medium | Keep scope minimal |
| 11 | `forge meta` | DEFER | Medium | Typer introspection is fragile; agents can use --help |

## Recommended Implementation Order (Revised)

1. `--non-interactive` (P0) -- unblocks all other testing
2. `--json` flag (P0) -- foundation, start with `train` + `eval` + `hardware`
3. Structured errors (P1) -- immediately useful once `--json` exists
4. `--set key=value` (P0) -- low effort, high impact
5. `train_result.json` (P2 -> promote to P1) -- low effort, critical for agent workflows
6. `forge config validate` (subset of #7) -- quick win
7. JSONL progress (#6) -- after #1 and #5 are stable
8. `--config -` stdin (#4) -- convenience, low priority
9. `forge config schema` (rest of #7) -- after validate works
10. `forge status --json` (#10) -- after `train_result.json` exists
11. `--run-id` naming only (#9) -- defer resume/caching
12. `forge meta` (#11) -- defer, reassess need

## Key Disagreement with Original Plan

The original plan puts `--set` before `--non-interactive` in implementation order. I recommend reversing this: `--non-interactive` should come first because:

1. It unblocks testing of all other features (you can't test `--json` on `forge train` if the command hangs on a confirmation prompt).
2. It's the single biggest blocker for agents today -- any prompt halts the entire workflow.
3. `--set` is valuable but agents can work around it by modifying YAML files directly.

I also recommend promoting `train_result.json` from P2 to P1 -- it's low effort (the `TrainResult` dataclass exists, just needs `json.dump()`) and high impact for agent result parsing.
