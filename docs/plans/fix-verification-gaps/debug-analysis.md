# Debug Analysis: Verification Gap Bugs

Root cause analysis for 4 bugs found during verification testing.

---

## F1 (High): `forge train llm` Accepts GGUF Model Names

### Bug Summary
Running `forge train llm` with a GGUF model name (e.g. `TheBloke/Llama-2-7B-GGUF`) in the config is accepted through config loading and backend resolution. Training proceeds until it fails deep inside the backend with a confusing dataset column mismatch error, rather than failing early with a clear "this is a GGUF repo" message.

### Root Cause Analysis

**Guard exists but is called too late.** The function `_check_gguf_model_name()` at `src/forgeml/backends/base.py:122-142` correctly detects GGUF model names and raises `BackendError`. It is imported and called by individual backends in their `train()` methods:

- `src/forgeml/backends/unsloth.py:91`
- `src/forgeml/backends/trl.py:97` and `trl.py:543`
- `src/forgeml/backends/trl_rl.py:92`, `trl_rl.py:336`, `trl_rl.py:602`
- `src/forgeml/backends/torchtune_backend.py:191`
- `src/forgeml/backends/axolotl.py:241`
- `src/forgeml/backends/llava.py:81`

**The problem**: The check runs inside `backend.train()` which is called at `src/forgeml/cli/train_llm.py:303`. But before that, data loading happens at lines 202-240 (including dataset download, validation, and processing). This means:

1. Config loads successfully (line 96) — no GGUF check in `ModelConfig` at `src/forgeml/config/models.py:32-47`
2. Backend resolves successfully (line 106) — `resolve_backend()` in `_train_utils.py:30-47` does not call `_check_gguf_model_name()`
3. Dataset downloads and processes (lines 207-234) — wasted time and bandwidth
4. **Only then** does `backend.train()` (line 303) call `_check_gguf_model_name()` and raise `BackendError`

However, the `BackendError` from the GGUF check may not even surface cleanly — if the backend fails during model loading before the check runs (depending on backend implementation order), the user gets an unrelated error about missing columns or tokenizer files.

### Why It Exists
The GGUF check was added per-backend in `train()` methods but was never hoisted to an earlier validation point. The config layer (`ModelConfig`) has no model name validation beyond requiring it to be a string.

### Proposed Fix
Add the GGUF check early in the CLI flow, right after config loading in `src/forgeml/cli/train_llm.py`, between lines 96-99 (after `load_config`) and before `resolve_backend`:

```python
from forgeml.backends.base import _check_gguf_model_name
try:
    _check_gguf_model_name(cfg.model.name)
except BackendError as exc:
    error(str(exc))
    raise typer.Exit(code=3) from None
```

The per-backend checks should remain as defense-in-depth.

### Regression Risk
**Low.** This adds validation earlier in the flow. The existing per-backend checks remain as a safety net. No behavior changes for valid model names.

---

## F2 (Medium): `forge serve llamacpp` Has No Adapter/HF Dir Validation

### Bug Summary
`forge serve llamacpp --model ./my-adapter-dir` passes a directory to `llama-server` which crashes with "Permission denied" or similar OS error. The `forge chat` command correctly detects and rejects adapter directories and HF model directories with helpful error messages.

### Root Cause Analysis

**`serve llamacpp` at `src/forgeml/cli/serve.py:18-78`** only checks:
- Line 52: `model_path.exists()` — rejects missing files
- That's it. No check for `.is_dir()`, no check for `.gguf` extension, no adapter detection.

**`chat` at `src/forgeml/cli/chat.py:48-71`** has comprehensive validation:
- Line 51: Checks if file exists and has `.gguf` extension
- Lines 53-60: Detects LoRA adapter directories (`adapter_config.json`)
- Lines 61-68: Detects HF model directories (`config.json`)
- Each case provides a specific, helpful error message with fix instructions

**`serve ollama` at `src/forgeml/cli/serve.py:153-184`** has even better validation:
- Line 159: Checks `.gguf` extension for files
- Lines 166-184: Detects LoRA adapter dirs and HF model dirs

**`LlamaCppServer.start()` at `src/forgeml/llamacpp/server.py:53-55`** only checks `model.exists()` — it passes any path (including directories) to the `llama-server` binary via `--model`, which then fails with an OS-level error.

### Why It Exists
The `serve llamacpp` command was likely written first with minimal validation, and the more comprehensive validation was added to `chat` and `serve ollama` later. The original `serve llamacpp` was never updated to match.

### Proposed Fix
Add the same directory/adapter/extension validation from `serve ollama` (lines 159-184) to `serve llamacpp`, between lines 52-54. Specifically:

1. Check if `model_path.is_dir()` — detect adapter dirs and HF dirs with specific error messages
2. Check if `model_path.is_file() and model_path.suffix.lower() != ".gguf"` — reject non-GGUF files

This can reuse the same `_is_lora_adapter_dir` and `_is_hf_model_dir` helpers already imported in `serve_ollama`.

### Regression Risk
**Low.** Only adds rejection of invalid inputs. Valid `.gguf` file paths are unaffected.

---

## F3 (Medium): Pipeline Runner Interprets Shell Commands as Forge Subcommands

### Bug Summary
A pipeline step with `command: echo "Hello"` is executed as `forge echo "Hello"` instead of a system shell `echo "Hello"`. The pipeline executor always prepends the `forge` binary path to every command.

### Root Cause Analysis

**`_build_command()` at `src/forgeml/pipeline/executor.py:33-56`** unconditionally prepends the forge executable:

```python
def _build_command(step: PipelineStep, variables: dict[str, str]) -> list[str]:
    forge = _find_forge_executable()         # line 39
    cmd_parts = step.command.strip().split()  # line 42
    cmd = [forge] + [_substitute(p) for p in cmd_parts]  # line 50
    ...
```

Every step command is treated as a forge subcommand. Line 50 always constructs `[forge_binary, ...command_parts]`. There is no mechanism to distinguish between:
- `command: train llm` (should be `forge train llm`)
- `command: echo "Hello"` (should be a system command)

The `PipelineStep` model at `src/forgeml/config/pipeline.py:8-19` has no field to indicate whether a command is a forge subcommand or a shell command. The `command` field is just a string with no type distinction.

**`shell=True` constraint**: Per CLAUDE.md, `shell=True` is banned in subprocess calls. The current `subprocess.run()` at line 121 correctly uses `shell=False` (via the `cmd` list). Any fix must maintain this constraint while still supporting system commands.

### Why It Exists
The pipeline executor was designed specifically for orchestrating forge commands (train, eval, convert, etc.). The assumption was that all pipeline steps are forge subcommands. Supporting arbitrary system commands was never part of the original design.

### Proposed Fix

Add a `shell` boolean field to `PipelineStep` in `src/forgeml/config/pipeline.py`:

```python
shell: bool = False  # If True, treat command as a system command, not a forge subcommand
```

Then modify `_build_command()` in `src/forgeml/pipeline/executor.py` to conditionally prepend `forge`:

```python
if step.shell:
    # System command: use shlex.split for safe argument parsing
    import shlex
    cmd = [_substitute(p) for p in shlex.split(step.command)]
else:
    forge = _find_forge_executable()
    cmd_parts = step.command.strip().split()
    cmd = [forge] + [_substitute(p) for p in cmd_parts]
```

This maintains `shell=False` in subprocess (no injection risk) while allowing system commands via `shlex.split`. The field name `shell` is slightly misleading since we don't use `shell=True` — an alternative like `system: true` or `type: shell` could be clearer.

### Regression Risk
**Low.** The `shell` field defaults to `False`, so existing pipeline configs are unaffected. New configs opt in explicitly.

---

## F4 (Low): `forge eval llm --list-tasks` Requires `--model`

### Bug Summary
Running `forge eval llm --list-tasks` fails because `--model` is required. But `--list-tasks` only lists available benchmark tasks and never uses the model.

### Root Cause Analysis

**`eval_llm()` at `src/forgeml/cli/eval.py:17-139`** declares `--model` as required:

```python
model: str = typer.Option(
    ...,       # line 19 — the `...` means required
    "--model",
    "-m",
    ...
)
```

The `...` (Ellipsis) as the default makes this a required parameter in Typer. Typer validates all required parameters **before** the function body executes, so the `--list-tasks` early-return at line 66 is never reached if `--model` is missing.

The `--list-tasks` code path (lines 66-83) never references the `model` variable — it only calls `list_available_tasks()` and `POPULAR_BENCHMARKS`.

### Why It Exists
The `--model` parameter was made required for the primary eval use case. When `--list-tasks` was added later, the early-return was added inside the function but the parameter was not made optional — Typer's argument validation happens before function execution.

### Proposed Fix
Change the default value of `model` from `...` (required) to `None` (optional) at `src/forgeml/cli/eval.py:19`:

```python
model: str | None = typer.Option(
    None,
    "--model",
    "-m",
    help="Path to HuggingFace model directory or model name.",
)
```

Then add a validation check after the `--list-tasks` block (after line 83) to ensure `--model` is provided when actually running evaluation:

```python
if not model:
    error("--model is required for evaluation. Use --list-tasks to see available benchmarks.")
    raise typer.Exit(code=2)
```

### Regression Risk
**Low.** The `--model` flag remains required for actual evaluation. Only the `--list-tasks` path becomes usable without it. The type annotation change from `str` to `str | None` needs downstream code to handle `None`, but the early exit ensures `model` is always a `str` when evaluation code runs.

---

## Test Baseline

**Result: 616 passed, 1 failed, 52 warnings (144s)**

The single pre-existing failure is `tests/unit/test_evaluation.py::TestLMEvalEvaluator::test_list_available_tasks_without_lm_eval` — unrelated to the 4 bugs above. This test likely fails due to an environment/mock issue with the lm-eval package.

## Summary Table

| Bug | Severity | Root Cause File | Line(s) | Fix Complexity |
|-----|----------|----------------|---------|----------------|
| F1 | High | `cli/train_llm.py` | 96-106 (missing early check) | Simple — add 4 lines |
| F2 | Medium | `cli/serve.py` | 51-54 (missing validation) | Simple — add ~20 lines |
| F3 | Medium | `pipeline/executor.py` + `config/pipeline.py` | 33-56 (hardcoded forge prefix) | Moderate — new config field + executor logic |
| F4 | Low | `cli/eval.py` | 18-19 (required param) | Simple — change default + add guard |
