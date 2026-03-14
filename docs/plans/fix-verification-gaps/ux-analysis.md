# UX Analysis: Verification Gaps and Bugs

This document analyzes the user experience impact of each bug (F1-F4) and gap (G2-G6) found in the verification report, and recommends the ideal UX for each fix.

---

## Existing UX Patterns in ForgeML CLI

Before analyzing each issue, here are the established CLI UX patterns that fixes should be consistent with:

1. **Error hierarchy**: `error()` (red X, stderr) for fatal/blocking issues, `warning()` (yellow triangle) for recoverable issues, `info()` (cyan i) for guidance.
2. **Actionable messages**: Error messages include concrete next-step commands (e.g., `forge convert gguf --model <dir>`). See `chat.py:55-68` and `serve.py:162-183` for good examples.
3. **Early validation**: Model/file existence is checked before heavy operations begin (e.g., `serve.py:52-54`, `eval.py:176-178`).
4. **Typed exit codes**: Each command family uses distinct exit codes (2 for config, 3 for backend, 6 for file/model, 7 for eval, 13 for pipeline, 14 for serving).
5. **Confirmation prompts**: Destructive or expensive operations use `typer.confirm()` with sensible defaults (`train_llm.py:165`, `train_llm.py:185`).
6. **Auto-detection with reporting**: When auto-detecting (backend, template, task type), the CLI prints what it detected (`chat.py:71`, `serve.py:374-375`).

---

## Bug Analysis

### F1 (High): GGUF Model Names Accepted for Training

**User Journey Impact:**
The user runs `forge train llm` with a config specifying `model: TheBloke/Llama-2-7B-GGUF`. The CLI:
1. Loads and validates config (passes -- the model name is syntactically valid)
2. Resolves the backend (passes)
3. Shows a full training summary with GGUF model name
4. User confirms "Start training?"
5. Downloads the GGUF repo (potentially multi-GB, minutes to hours)
6. Fails during dataset processing with an opaque column mismatch error

The user has wasted significant time and bandwidth. The failure message does not mention GGUF or suggest using a base model.

**Existing Pattern Comparison:**
`forge init` already warns about GGUF model names in `_prompt_model_name()` (init_cmd.py:415-421). This is the correct pattern -- detect "gguf" in the model name and suggest the base model. However, `forge train llm` does not replicate this check.

**Ideal UX:**
- During config validation or immediately after config load in `train_llm.py`, check if `cfg.model.name` contains "gguf" (case-insensitive).
- Show `error()` with: "'{model_name}' appears to be a GGUF model repo. GGUF models cannot be used for training (they lack tokenizer and weight files). Use the base model instead: '{suggested_base_name}'"
- Use the same regex from `init_cmd.py:416` to strip the GGUF suffix and suggest the base model.
- Exit with code 2 (config error).
- This should happen *before* the training summary and confirmation prompt -- no point asking the user to confirm a doomed run.

**Suggested Tests:**
- Unit test: config with `model.name = "TheBloke/Llama-2-7B-GGUF"` triggers early exit with code 2 and message containing "GGUF" and "base model".
- Unit test: config with `model.name = "unsloth/Llama-3.2-3B"` passes through without GGUF warning.
- Unit test: GGUF suffix stripping regex produces reasonable base model suggestions for common GGUF repos.

---

### F2 (Medium): `forge serve llamacpp` Lacks Directory/Adapter Validation

**User Journey Impact:**
The user runs `forge serve llamacpp --model ./output/my-lora-adapter/`. The CLI:
1. Checks `model_path.exists()` -- passes (it's a directory)
2. Passes the directory to `LlamaCppServer.start()`
3. llama-server crashes with raw "Permission denied" or similar OS error
4. User sees an unhelpful exception traceback with no guidance

**Existing Pattern Comparison:**
`forge serve ollama` (serve.py:158-184) has **excellent** validation: it checks for non-GGUF files, LoRA adapter directories, HuggingFace model directories, and provides specific remediation for each case. `forge chat` (chat.py:53-68) also validates adapter and HF directories with clear next-step messages. `forge serve llamacpp` is the only serve/chat path that lacks these checks.

**Ideal UX:**
- After the `model_path.exists()` check in `serve_llamacpp()`, add the same validation cascade as `serve_ollama()`:
  1. If `model_path.is_dir()` and contains `adapter_config.json` -> error: "This is a LoRA adapter directory. Merge first, then convert to GGUF."
  2. If `model_path.is_dir()` and contains `config.json` -> error: "This is a HuggingFace model directory. Convert to GGUF first: forge convert gguf --model {path}"
  3. If `model_path.is_dir()` (other) -> error: "Expected a .gguf file, got a directory."
  4. If `model_path.is_file()` and suffix != ".gguf" -> warning: "File does not have .gguf extension. Are you sure this is a GGUF model?"
- Use exit code 6 (consistent with other model file errors in serve/chat).

**Suggested Tests:**
- CLI test: `forge serve llamacpp --model <lora_adapter_dir>` exits with code 6 and message containing "LoRA adapter".
- CLI test: `forge serve llamacpp --model <hf_model_dir>` exits with code 6 and message containing "convert" and "gguf".
- CLI test: `forge serve llamacpp --model <random_dir>` exits with code 6 and message containing "directory".
- CLI test: `forge serve llamacpp --model some_file.bin` shows warning about extension.

---

### F3 (Medium): Pipeline Runner Interprets Shell Commands as Forge Subcommands

**User Journey Impact:**
The user writes a pipeline YAML with:
```yaml
steps:
  - name: greet
    command: echo "Hello"
```
Expected: Runs `echo "Hello"` as a shell command.
Actual: Runs `forge echo "Hello"` -- fails with "No such command 'echo'".

This is a fundamental design mismatch. The pipeline executor (`executor.py:39-50`) always prepends the `forge` executable to every command. There is no escape hatch for running arbitrary shell commands, despite pipelines being a natural place to orchestrate mixed workflows.

**Existing Pattern Comparison:**
No other ForgeML command has this issue because no other command constructs subprocess calls by prepending `forge`. The docstring says "Runs individual pipeline steps as subprocesses (using ``forge`` commands)" -- the intent is forge-only, but this is not communicated to the user.

**Ideal UX (two options):**

**Option A (Minimal -- document the constraint):**
- Validate step commands at load time: if a command does not match a known forge subcommand (train, eval, convert, serve, etc.), emit a clear error: "Step '{name}' command '{command}' is not a valid forge subcommand. Pipeline steps must be forge commands (e.g., 'train llm', 'eval llm', 'convert gguf')."
- List valid subcommands in the error message.

**Option B (Better UX -- support shell commands):**
- Add a `type` field to PipelineStep: `type: forge` (default) or `type: shell`.
- When `type: shell`, run the command directly without prepending `forge`.
- This keeps backward compatibility while enabling mixed workflows.
- The `--dry-run` output should clearly show whether each step is a forge command or shell command.

Recommendation: **Option B** is better UX because pipelines naturally need shell glue (data preprocessing scripts, file copies, notifications). Option A is a reasonable interim fix.

**Suggested Tests:**
- Pipeline with `command: echo "test"` should either (A) fail with a clear error naming valid subcommands, or (B) succeed when `type: shell` is set.
- Pipeline with `command: train llm` should work regardless.
- `--dry-run` should show the full resolved command for each step.

---

### F4 (Low): `forge eval llm --list-tasks` Requires Unused `--model` Flag

**User Journey Impact:**
User wants to browse available benchmarks before deciding on a model. Runs `forge eval llm --list-tasks`. Typer immediately errors: "Missing option '--model'". User must provide a dummy model name to list tasks.

**Existing Pattern Comparison:**
The `--model` flag is declared with `...` (required) at the Typer level (eval.py:18-22). The `--list-tasks` branch (eval.py:66-83) never uses `model`. This is a Typer limitation -- Typer validates required options before the function body runs.

**Ideal UX:**
- Change `--model` default from `...` (required) to `None` (optional).
- Add validation after the `--list-tasks` branch: if `model` is None and `--list-tasks` is not set, error with "No model specified. Use --model to provide a model path."
- This lets `--list-tasks` work standalone.
- The error message when `--model` is missing should suggest both: `--model <path>` for evaluation, and `--list-tasks` to browse benchmarks.

**Suggested Tests:**
- `forge eval llm --list-tasks` succeeds without `--model`.
- `forge eval llm` (no flags) shows error mentioning both `--model` and `--list-tasks`.
- `forge eval llm --model foo --tasks arc_challenge` continues to work.

---

## Gap Analysis

### G2 (Medium): Tabular Templates Reference `./data/train.csv` but No Sample CSV Generated

**User Journey Impact:**
User runs `forge init my-project --template tabular/classification`. The config says `path: ./data/train.csv`. User runs `forge train ml`. Training fails: "File not found: ./data/train.csv".

Wait -- actually, looking at `init_cmd.py:688-696`, sample CSV files **are** generated for tabular templates. The `_generate_iris_csv()`, `_generate_regression_csv()`, and `_generate_timeseries_csv()` functions create files in `data/`. However, the timeseries template generates `data/timeseries.csv`, not `data/train.csv`. This needs verification: does the timeseries template config reference `./data/train.csv` or `./data/timeseries.csv`?

**Ideal UX:**
- Ensure each tabular template config's `path:` field matches the actual generated filename.
- For classification and regression: `./data/train.csv` should match `_generate_iris_csv(data_dir / "train.csv")` -- this appears correct.
- For timeseries: verify the template references `./data/timeseries.csv` (matching `_generate_timeseries_csv(data_dir / "timeseries.csv")`).
- After generation, print `info()` with the generated file path so the user knows where to find the sample data.
- If using `--no-interactive`, the same data should still be generated.

**Suggested Tests:**
- `forge init test-proj --template tabular/classification --no-interactive` creates `data/train.csv`.
- `forge init test-proj --template tabular/regression --no-interactive` creates `data/train.csv`.
- `forge init test-proj --template tabular/timeseries --no-interactive` creates the CSV file referenced by the config.
- Each generated CSV has a valid header and >0 data rows.

---

### G3 (Low): No `pyproject.toml` Persisted After `forge init`

**User Journey Impact:**
User runs `forge init my-project`. The setup_project function writes a `pyproject.toml` for `uv sync` to use, and `uv sync` runs successfully. But after completion, the user finds no `pyproject.toml` in their project. The init_cmd.py success output (line 889) conditionally prints `pyproject.toml` only `if (project_dir / "pyproject.toml").exists()`, suggesting it should be there.

Looking at `venv/manager.py:298`, `_write_project_pyproject()` is called, which writes the file at line 177. It should persist. The issue may be that `uv sync` succeeds but then something removes it, or the file write is in the `uv` branch only (not the pip fallback). The pip fallback path (line 301+) does NOT write a pyproject.toml.

**Ideal UX:**
- The `pyproject.toml` should always be written, regardless of whether `uv` or `pip` is used. It serves as project metadata beyond just `uv sync`.
- After init, the project structure listing should consistently show `pyproject.toml`.
- If the file is intentionally ephemeral, it should not be listed in the success output.

**Suggested Tests:**
- `forge init test-proj` with `uv` available: `pyproject.toml` exists after init.
- `forge init test-proj` without `uv`: `pyproject.toml` still exists (or is explicitly not shown in output).

---

### G4 (Low): `backend_config` Escape Hatch Only Consumed by Axolotl + Torchtune

**User Journey Impact:**
User reads the docs, adds `backend_config` with custom options for TRL or Unsloth. Training runs without error (Pydantic accepts it since `backend_config` is `dict[str, Any]`), but the custom options are silently ignored. The user has no way to know their overrides were not applied.

**Existing Pattern Comparison:**
Axolotl (axolotl.py:146-154) and torchtune (torchtune_backend.py:111-113) read `backend_config` and merge it into their native configs. Other backends never reference it.

**Ideal UX:**
- **Minimum**: If `backend_config` is set and the resolved backend does not consume it, emit `warning()` during training: "backend_config is set but the '{backend_name}' backend does not use it. These keys will be ignored: {keys}".
- **Better**: Each backend that can consume `backend_config` should declare a class attribute like `supports_backend_config = True`. The training flow checks this and warns accordingly.
- This is not a breaking issue (no crash, no wrong results), but silent data loss of user intent is poor UX.

**Suggested Tests:**
- Training with TRL backend + `backend_config` set -> warning emitted about ignored keys.
- Training with Axolotl backend + `backend_config` set -> no warning (keys consumed).
- Training with no `backend_config` -> no warning regardless of backend.

---

### G5 (Low): `GatedRepoError` Not Caught Directly

**User Journey Impact:**
When a user tries to access a gated HuggingFace dataset without authentication, the error is caught by string matching (`"gated" in error_msg.lower() or "401" in error_msg or "403" in error_msg` at loader.py:211). This works but is fragile -- if HuggingFace changes their error message format, the check could fail, and the user would see a raw exception instead of the helpful "Set the HF_TOKEN environment variable" message.

**Existing Pattern Comparison:**
The pattern is consistently applied across loaders (loader.py:211, vision_loader.py:105, vision_loader.py:721), so at least it fails uniformly. But all three rely on string matching rather than exception type.

**Ideal UX:**
- Import and catch `huggingface_hub.errors.GatedRepoError` (available since `huggingface_hub>=0.14`) directly, alongside the existing string matching as a fallback.
- The try/except chain should be: catch `GatedRepoError` first (specific), then `Exception` with string matching (fallback for older hub versions or unexpected error formats).
- Error message should remain the same: mention HF_TOKEN with the export command.

**Suggested Tests:**
- Mock `GatedRepoError` raise -> verify the friendly error message is shown.
- Mock generic exception with "gated" in message -> verify fallback string matching still works.

---

### G6 (Low): `OptunaConfig` Uses `extra="forbid"` Without `enabled` Field

**User Journey Impact:**
User follows documentation that says to add `enabled: true` to their optuna config block:
```yaml
optuna:
  enabled: true
  n_trials: 10
```
Pydantic validation fails with: "Extra inputs are not permitted ['enabled']". The error is technically correct but confusing because the user followed the docs.

**Existing Pattern Comparison:**
`LoRAConfig` (in the same models.py) has an `enabled: bool = False` field, establishing a convention that optional feature blocks use `enabled` to toggle them on/off. `OptunaConfig` breaks this convention by relying on presence/absence of the `optuna:` key in YAML rather than an `enabled` field.

**Ideal UX (two options):**

**Option A (Fix docs):**
- Remove `enabled: true` from documentation examples.
- Document that the `optuna:` section's presence alone enables search.
- Add a note: "To disable Optuna search, remove or comment out the entire `optuna:` section."

**Option B (Fix code to match docs):**
- Add `enabled: bool = True` to `OptunaConfig`.
- In the training flow, check `cfg.optuna is not None and cfg.optuna.enabled` before running search.
- This matches the `LoRAConfig` convention and makes the toggle explicit.

Recommendation: **Option B** is better UX. It's more consistent with `LoRAConfig`, and it lets users disable search without deleting their tuned config:
```yaml
optuna:
  enabled: false  # temporarily disabled
  n_trials: 50
  search_space: { ... }
```

**Suggested Tests:**
- Config with `optuna: { enabled: true, n_trials: 5 }` passes validation.
- Config with `optuna: { enabled: false, n_trials: 5 }` passes validation; search is skipped.
- Config with `optuna: { n_trials: 5 }` defaults `enabled` to `true` and runs search.

---

## Priority Summary

| ID | Severity | UX Impact | Fix Complexity | Recommendation |
|----|----------|-----------|---------------|----------------|
| F1 | High | Wastes minutes-hours of download time | Low (add regex check) | Fix first |
| F2 | Medium | Cryptic OS error, no guidance | Low (copy validation from serve_ollama) | Fix second |
| F3 | Medium | Silent wrong behavior, confusing failure | Medium (design decision needed) | Fix third |
| F4 | Low | Minor annoyance, easy workaround | Low (change default to None) | Quick fix |
| G2 | Medium | Broken first-run experience for tabular | Low (verify file paths match) | Verify and fix if needed |
| G6 | Low | Doc/code mismatch, confusing validation error | Low (add enabled field) | Quick fix |
| G4 | Low | Silent ignore of user intent | Medium (backend introspection) | Warn only |
| G5 | Low | Fragile but currently working | Low (add except clause) | Incremental improvement |
| G3 | Low | Missing file, cosmetic | Low (always write pyproject.toml) | Quick fix |
