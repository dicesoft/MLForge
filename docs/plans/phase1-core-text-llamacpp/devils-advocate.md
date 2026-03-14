# Phase 1 Devil's Advocate Analysis

## ForgeML: Core Text + llama.cpp (Weeks 1-4)

**Author**: Devil's Advocate (Multi-Perspective Planning Team)
**Date**: 2026-02-25
**Status**: Review Required Before Implementation Begins

---

## Executive Summary

Phase 1 as currently scoped is **critically overloaded**. It attempts to deliver 9 CLI commands, 2 training backends, a full config system, hardware detection, monitoring integration, and complete llama.cpp lifecycle management -- all in 4 weeks, starting from a skeleton that contains exactly 3 stub commands and zero real logic. The design document is 1,680+ lines of ambitious architecture, but the codebase is ~40 lines of actual code. The gap between design and reality is the primary risk.

This analysis identifies **7 critical risks**, **12 high risks**, and **16 medium risks** that must be addressed before or during implementation.

---

## Table of Contents

1. [Scope and Feasibility Risks](#1-scope-and-feasibility-risks)
2. [Technical Risks](#2-technical-risks)
3. [Design Risks](#3-design-risks)
4. [Edge Cases and Failure Modes](#4-edge-cases-and-failure-modes)
5. [Security Risks](#5-security-risks)
6. [Alternative Approaches](#6-alternative-approaches)
7. [Testing Challenges](#7-testing-challenges)
8. [What Could Break Existing Functionality](#8-what-could-break-existing-functionality)
9. [Recommended Scope Reductions](#9-recommended-scope-reductions)
10. [What Could Go Wrong Checklist](#10-what-could-go-wrong-checklist)

---

## 1. Scope and Feasibility Risks

### RISK-S1: Phase 1 is 2-3x overscoped [CRITICAL]

**The math does not work.** Phase 1 demands implementation of:

| Component | Estimated Effort (solo dev) | Complexity |
|---|---|---|
| Click-to-Typer migration + 9 commands | 3-4 days | Medium |
| Task taxonomy system | 2-3 days | Medium |
| Config system (YAML + JSON Schema + Pydantic validation + task templates) | 4-5 days | High |
| Hardware auto-detection (NVIDIA, AMD, Apple, CPU) | 2-3 days | High |
| Unsloth backend (SFT + QLoRA) | 4-5 days | High |
| TRL backend (SFT + DPO) | 3-4 days | High |
| HF datasets integration + format auto-detection | 3-4 days | Medium |
| MLflow + TensorBoard monitoring | 2-3 days | Medium |
| llama.cpp auto-install + build | 3-5 days | Very High |
| llama.cpp convert + quantize + imatrix | 3-4 days | High |
| llama.cpp serve (server mode) | 2-3 days | Medium |
| Ollama Modelfile generation + registration | 1-2 days | Low |
| `forge chat` (interactive GGUF chat) | 2-3 days | Medium |
| Testing + integration tests | 5-7 days | High |
| Error handling, edge cases, polish | 3-5 days | Medium |

**Conservative total: 37-55 working days.** That is 7.5-11 weeks for a single developer, or 4-6 weeks for two developers working in parallel on decoupled components. Attempting this in 4 weeks means either cutting corners severely (shipping buggy, half-tested code) or delivering at most 50-60% of the scope.

**Mitigation**: See [Section 9: Recommended Scope Reductions](#9-recommended-scope-reductions).

### RISK-S2: Hidden inter-component dependencies create serial bottlenecks [HIGH]

The components are more coupled than they appear:

```
forge train llm --> depends on --> Config system (must be done first)
                --> depends on --> HF datasets integration (data loading)
                --> depends on --> Hardware detection (batch size, quant level)
                --> depends on --> Monitoring (MLflow/TB callbacks)
                --> depends on --> Backend abstraction (Unsloth/TRL interfaces)

forge convert gguf --> depends on --> llama.cpp auto-install + build
                   --> depends on --> Config system
                   --> depends on --> Successful training output (needs test models)

forge serve llamacpp --> depends on --> llama.cpp auto-install + build
                     --> depends on --> forge convert gguf (needs GGUF to serve)

forge chat --> depends on --> llama.cpp auto-install + build
           --> depends on --> Config system
```

The config system and llama.cpp auto-build are on the **critical path**. If either slips by even a few days, everything downstream is blocked.

**Mitigation**: Implement the config system and llama.cpp manager in Week 1. Accept that both will be minimally viable and iterate later.

### RISK-S3: No existing infrastructure to build on [HIGH]

The current codebase contains:
- `cli.py`: 40 lines, 3 Click stub commands that print strings
- `__init__.py`: 3 lines (version only)
- `test_cli.py`: 22 lines testing that help text renders
- `example.yaml`: 23 lines of flat config (incompatible with the new schema design)
- `pyproject.toml`: Basic deps (click, pyyaml, rich -- notably missing typer, torch, transformers, etc.)

There is zero reusable logic. Every module described in the design document must be written from scratch. This is not "extending existing functionality" -- this is a greenfield build disguised as an iteration.

**Mitigation**: Acknowledge this is a greenfield project. Adjust timeline expectations. Do not assume any existing code accelerates delivery.

### RISK-S4: The design document describes Phase 4 architecture but expects Phase 1 implementation [MEDIUM]

The backend abstraction layer (`BaseBackend`, `LLMBackend`, `VisionBackend`, `AudioBackend`, `MultimodalBackend`, `GGUFConverter`) is designed for the full universal toolkit. Phase 1 only needs text/LLM. Building the full abstraction now means:
- Writing interfaces for backends that will not exist for 2+ months
- Making design decisions about vision/audio/multimodal before understanding those domains
- Over-engineering the foundation at the cost of shipping Phase 1 features

**Mitigation**: Implement only `LLMBackend` and `GGUFConverter` for Phase 1. Defer `BaseBackend`, `VisionBackend`, `AudioBackend`, `MultimodalBackend` to Phase 2+. Accept that you will refactor when adding new modalities -- that is acceptable.

---

## 2. Technical Risks

### RISK-T1: Unsloth version/CUDA compatibility is fragile [CRITICAL]

Unsloth's installation requirements are notoriously specific:
- Requires exact PyTorch + CUDA version combinations
- Does not work on AMD GPUs (ROCm)
- Does not work on Apple Silicon (MPS) -- CPU-only fallback is extremely slow
- Updates frequently with breaking API changes
- The `unsloth` pip package vs `unsloth[colab-new]` vs building from source all behave differently
- bitsandbytes (required for QLoRA) has its own CUDA version requirements and historically has been broken on Windows

**Specific failure scenarios:**
1. User has CUDA 12.4 but Unsloth requires CUDA 12.1 -- cryptic error at import time
2. User installs unsloth, but bitsandbytes fails to find `libcuda.so` -- training crashes
3. Unsloth 2026.x introduces breaking API change to `FastLanguageModel.from_pretrained()` -- ForgeML breaks without code change
4. User on Windows without WSL -- bitsandbytes historically broken on native Windows

**Mitigation**:
- Pin exact dependency versions in `pyproject.toml` extras (e.g., `unsloth==2025.x.y`)
- Implement a `check_requirements()` method that validates CUDA/torch/unsloth compatibility BEFORE attempting training
- Provide clear error messages: "Unsloth requires NVIDIA GPU with CUDA 12.1+. Detected: AMD Radeon RX 7900. Consider using the TRL backend instead."
- Test against at least 2 CUDA versions in CI
- Wrap all Unsloth imports in try/except with actionable error messages

### RISK-T2: llama.cpp build-from-source on Windows is a major pain point [CRITICAL]

The design document assumes `git clone` + `cmake -B build` + `cmake --build build` will work. On Windows, this requires:
- Git for Windows
- CMake (>= 3.21)
- Visual Studio Build Tools 2019+ (the full C++ workload -- ~6 GB download)
- For CUDA: CUDA Toolkit matching the user's driver version
- For Vulkan: Vulkan SDK

**Most Windows users do not have Visual Studio Build Tools installed.** The auto-build will fail with cryptic CMake errors like "No CMAKE_CXX_COMPILER could be found."

**Specific failure scenarios:**
1. User runs `forge convert gguf` for the first time. llama.cpp auto-builds. CMake is not installed. Error: "cmake: command not found." User does not know what CMake is.
2. CMake is installed but no C++ compiler. Error: "The CXX compiler identification is unknown." User has no idea what to do.
3. CUDA Toolkit version 12.6 installed, but llama.cpp CMakeLists requires specific CUDA architecture flags that do not match the user's GPU.
4. Build succeeds but `convert_hf_to_gguf.py` requires specific Python packages (gguf, sentencepiece, protobuf) that conflict with ForgeML's environment.
5. Corporate firewall blocks `git clone` from github.com.
6. User has multiple Python installations -- llama.cpp's Python scripts use the wrong one.

**Mitigation**:
- **Primary**: Use pre-built llama.cpp binaries from GitHub releases for Windows and macOS. Only build from source on Linux or when the user explicitly opts in.
- **Fallback**: Detect missing build tools and provide platform-specific installation instructions (not just "install CMake").
- Ship a `forge doctor` or `forge setup` command that validates all prerequisites.
- For `convert_hf_to_gguf.py`: vendor it or run it in a subprocess with the correct Python environment.

### RISK-T3: Dependency conflict hell (torch + unsloth + trl + transformers + bitsandbytes) [CRITICAL]

This is the single most common pain point in the ML Python ecosystem. The dependency chain is:

```
forgeml
├── torch >= 2.0 (but which CUDA? cu118? cu121? cu124? CPU?)
├── transformers >= 4.40 (but unsloth may require <= 4.45)
├── trl >= 0.8 (but requires specific transformers version)
├── unsloth (requires specific torch + transformers + bitsandbytes)
├── bitsandbytes >= 0.43 (requires specific CUDA)
├── peft >= 0.11 (must match transformers)
├── datasets >= 2.19
├── accelerate >= 0.30 (must match transformers)
├── mlflow >= 2.12
└── tensorboard >= 2.16
```

Any version mismatch causes silent failures or import errors. For example:
- `transformers` 4.47 may change the `Trainer` API in ways TRL 0.8 does not expect
- `unsloth` patches `transformers` internals at import time -- new transformers versions break these patches
- `bitsandbytes` 0.44 drops support for CUDA 11.8 -- users with older GPUs are locked out

**Mitigation**:
- Define strict version ranges (not just minimums) for the `[training]` extra
- Test the exact dependency set in CI before every release
- Consider shipping a `requirements-lock.txt` or using `uv` for reproducible installs
- Document known-good version combinations
- Implement `forge doctor` to check for version mismatches at runtime

### RISK-T4: VRAM estimation and OOM handling [HIGH]

The design document includes a hardware recommendation matrix, but real VRAM usage is model-specific, sequence-length-specific, and batch-size-specific. A 7B model with 4-bit QLoRA at seq_length=2048 and batch_size=4 uses ~12 GB. Change seq_length to 4096 and it jumps to ~18 GB. Users will not know this.

**Specific failure scenarios:**
1. User's GPU has 8 GB VRAM. Auto-detection recommends "up to 7B" model. User picks Llama 3.1 8B with seq_length=4096. OOM after 200 steps when gradient accumulation buffers fill up.
2. Training appears to work but uses system RAM swap -- training takes 100x longer, no error shown.
3. User runs training + llama.cpp server simultaneously -- both compete for VRAM.
4. OOM during LoRA merge step (after successful training) -- user loses the ability to export even though training succeeded.

**Mitigation**:
- Implement a `dry_run` mode that estimates peak VRAM before starting training
- Catch `torch.cuda.OutOfMemoryError` and suggest reducing batch_size or seq_length
- Monitor VRAM usage during training and warn when approaching limits
- Save checkpoints frequently so OOM does not lose all progress
- Recommend `gradient_checkpointing: true` by default for models > 3B

### RISK-T5: Cross-platform GPU detection is unreliable [HIGH]

The design assumes reliable GPU detection via:
- `nvidia-smi` for NVIDIA GPUs
- `rocm-smi` for AMD GPUs
- Checking for Apple Silicon via platform detection

**Problems:**
1. `nvidia-smi` may not be on PATH even when NVIDIA drivers are installed (Windows)
2. `nvidia-smi` reports total VRAM, not available VRAM -- other processes may be using the GPU
3. WSL2 GPU passthrough makes detection inconsistent (reports host GPU but CUDA may not be configured)
4. Docker/container environments may not expose GPU info the same way
5. Multiple GPUs with different VRAM -- which one to recommend for?
6. AMD ROCm detection on Linux requires specific kernel modules

**Mitigation**:
- Use `torch.cuda.is_available()` and `torch.cuda.get_device_properties()` as the primary detection method (reliable if torch is installed with CUDA)
- Fall back to `nvidia-smi` parsing only when torch is not yet installed
- Report both total and available VRAM
- Handle multi-GPU by defaulting to the first GPU but allowing `--device` override

### RISK-T6: HuggingFace rate limiting and network failures [HIGH]

`forge train llm` will download models (2-16 GB) and datasets (variable size) from HuggingFace Hub. Multiple failure modes:

1. HF Hub rate limits anonymous downloads -- user gets HTTP 429 after a few model downloads
2. Model download interrupted at 80% (network drop, laptop sleep) -- no resume, starts over
3. Gated models (Llama 3.1, Gemma) require HF token -- user gets cryptic 401 error
4. User behind corporate proxy -- `huggingface_hub` library does not respect `HTTPS_PROXY` by default in all configurations
5. Dataset too large for disk -- download fills disk, crash
6. HF Hub API changes (they have changed the API format multiple times)

**Mitigation**:
- Validate HF token exists for gated models BEFORE starting download
- Use `huggingface_hub` library (not raw requests) -- it handles resume and caching
- Show download progress with `rich` progress bars
- Check available disk space before downloading
- Catch and translate HTTP errors into user-friendly messages
- Support `HF_HOME` / `HUGGINGFACE_HUB_CACHE` environment variables

### RISK-T7: Python 3.10/3.11/3.12 compatibility matrix [MEDIUM]

PyTorch, Unsloth, and bitsandbytes have different Python version support:
- PyTorch 2.5+: supports 3.9-3.12
- Unsloth: historically lags behind Python 3.12 support
- bitsandbytes: Python 3.12 support was added late, may have issues
- Some ML libraries still do not support Python 3.13

The `pyproject.toml` says `requires-python = ">=3.10"` with no upper bound. A user on Python 3.13 will install ForgeML, then hit import errors from torch/unsloth.

**Mitigation**:
- Set `requires-python = ">=3.10,<3.13"` until all dependencies are verified on 3.13
- Test in CI on 3.10, 3.11, and 3.12
- Print Python version in `forge hardware` output

### RISK-T8: Large file handling (GGUF models are 2-50 GB) [MEDIUM]

GGUF conversion produces very large files. A 7B model at f16 is ~14 GB. Batch quantization to 4 formats produces ~30 GB of output. Users may not expect this.

**Specific failure scenarios:**
1. Disk fills up during quantization -- partial GGUF written, file is corrupt
2. User on laptop with 256 GB SSD -- training output + GGUF takes 60+ GB
3. `forge convert quantize --quant q4_k_m,q5_k_m,q8_0` runs sequentially -- takes hours, no progress indicator
4. User Ctrl+C during quantization -- partial output file left on disk
5. imatrix generation reads the entire f16 GGUF into memory -- OOM on systems with < 32 GB RAM

**Mitigation**:
- Check available disk space before starting conversion/quantization
- Show progress bars for all long-running operations
- Use atomic file operations (write to temp, rename on success)
- Clean up partial files on failure/interrupt
- Warn about expected output sizes before starting batch quantization

### RISK-T9: llama.cpp convert_hf_to_gguf.py is a moving target [MEDIUM]

The `convert_hf_to_gguf.py` script in llama.cpp is updated frequently. It:
- Adds support for new model architectures (breaking changes to CLI args)
- Changes output format versions
- Requires specific Python dependencies (gguf, sentencepiece, protobuf, numpy)
- May conflict with ForgeML's installed Python packages

If ForgeML pins llama.cpp to a specific commit, users cannot convert newer models. If ForgeML tracks HEAD, the conversion script may break without warning.

**Mitigation**:
- Pin llama.cpp to a tested release tag (not HEAD)
- Allow users to override the llama.cpp path for custom builds
- Run `convert_hf_to_gguf.py` in a subprocess to isolate its Python dependencies
- Test conversion against at least 3 model architectures (Llama, Mistral, Qwen)

### RISK-T10: MLflow setup is non-trivial for first-time users [MEDIUM]

The design assumes MLflow "just works." In reality:
- MLflow requires a tracking server for multi-run comparison (not just file logging)
- Default file-based tracking creates a `mlruns/` directory with cryptic UUID subdirectories
- MLflow UI (`mlflow ui`) must be run as a separate process
- Integrating MLflow callbacks into Unsloth/TRL training loops requires understanding their respective Trainer APIs
- MLflow + TensorBoard simultaneously may cause log duplication

**Mitigation**:
- Default to TensorBoard only (simpler, already integrated with HF Trainer)
- Make MLflow opt-in via config: `monitoring.backend: tensorboard | mlflow | both`
- Defer W&B integration to Phase 2
- Provide `forge monitor start` that launches TensorBoard pointing at the correct log directory

### RISK-T11: Ollama may not be installed or may be an incompatible version [LOW]

`forge serve ollama` calls `ollama create` as a subprocess. If Ollama is not installed, this fails. Ollama also has minimum version requirements for certain model formats.

**Mitigation**:
- Check for Ollama binary before attempting registration
- Print clear error: "Ollama not found. Install from https://ollama.com"
- Verify Ollama version supports the GGUF format version being registered

---

## 3. Design Risks

### RISK-D1: Click-to-Typer migration is unnecessary churn [HIGH]

The current codebase uses Click. The design doc mandates Typer. Both are maintained by the same ecosystem (Typer wraps Click). The migration requires:
- Rewriting all CLI commands
- Rewriting all tests (from `CliRunner` to Typer's test client)
- Learning Typer's type-annotation-based CLI definition
- Dealing with Typer's limitations (e.g., no direct equivalent of Click's `@pass_context` pattern, some Click features like custom parameter types require dropping back to Click)

**The current Click code is 3 stub commands.** There is nothing meaningful to migrate. The question is: does Typer provide enough benefit to justify the cognitive overhead of learning its patterns?

**Typer advantages**: Type annotations, auto-generated help, easier nested subcommands.
**Typer disadvantages**: Thin wrapper over Click (still need Click knowledge for advanced use), some features are less discoverable, the project has had periods of slow maintenance.

**Mitigation**:
- **Option A**: Stay with Click. It is already in pyproject.toml, already used, well-documented, and the team knows it. Use `rich-click` for beautiful output.
- **Option B**: If Typer is chosen, just start fresh with Typer (do not "migrate" -- the current code is trivially small). Delete the old stubs and write new commands.

### RISK-D2: Config system is over-engineered for Phase 1 [HIGH]

The design specifies: YAML config + JSON Schema validation + Pydantic models + task-specific templates + config inheritance + CLI overrides. This is at least 3 separate validation layers.

For Phase 1 (2 task types: text/chat, text/instruction, plus DPO), a simpler approach would suffice:
- YAML config loaded with `yaml.safe_load()`
- Pydantic models for validation (this gives you type checking AND serialization)
- JSON Schema can be auto-generated from Pydantic models (do not write them separately)

Building JSON Schema by hand AND Pydantic models is maintaining two parallel type systems. They will drift.

**Mitigation**:
- Use Pydantic v2 models as the single source of truth
- Generate JSON Schema from Pydantic (`model.model_json_schema()`) for IDE autocompletion
- Defer config inheritance and template system to Phase 2
- Start with a single flat config per training run

### RISK-D3: Backend abstraction layer is premature for 2 backends [MEDIUM]

The design specifies `BaseBackend` -> `LLMBackend` -> `UnslothBackend` / `TRLBackend`. With only 2 concrete implementations, the abstraction is speculative. You do not yet know what the right abstraction looks like because you have not implemented enough backends to see the patterns.

**The risk**: You design the wrong abstraction, then every future backend has to work around it. Premature abstraction is worse than no abstraction because it constrains future design.

**Mitigation**:
- Implement `UnslothBackend` and `TRLBackend` as concrete classes first
- Extract the common interface AFTER both work and you can see what is actually shared
- Use duck typing or `Protocol` (structural subtyping) instead of ABC inheritance -- this lets backends be added without modifying the base class

### RISK-D4: Task taxonomy is larger than needed for Phase 1 [MEDIUM]

The full taxonomy has 30+ task types across 6 modalities. Phase 1 needs exactly 3: `text/chat`, `text/instruction`, and `text/dpo`. Implementing the full taxonomy system (with format auto-detection for all 30+ types) is wasted effort.

**Mitigation**:
- Implement task type as a simple enum/string for Phase 1
- Validate against a hardcoded list of supported tasks
- Defer the hierarchical taxonomy system and format auto-detection to Phase 2

### RISK-D5: The entry point name conflicts [LOW]

`pyproject.toml` defines the entry point as `forgeml = "forgeml.cli:main"` but the design document uses `forge` as the command name throughout. These are different. Users will type `forge` and get "command not found."

**Mitigation**: Change the entry point to `forge = "forgeml.cli:main"` in pyproject.toml. But first verify the `forge` package name is not already taken on PyPI (it is -- `forge` is an existing Python package).

---

## 4. Edge Cases and Failure Modes

### 4.1 Training Failures

| Scenario | Expected Behavior | Risk Level |
|---|---|---|
| User has no GPU (CPU-only) | Detect CPU, warn about slow training, fall back to TRL (Unsloth requires GPU) | HIGH |
| CUDA version mismatch | Detect at startup, show specific mismatch, suggest fix | HIGH |
| OOM during training | Catch exception, suggest reducing batch_size/seq_length, save last checkpoint | HIGH |
| OOM during LoRA merge | Catch exception, suggest CPU merge, keep adapter files | MEDIUM |
| Training interrupted (Ctrl+C) | Save current checkpoint, clean up temp files, exit cleanly | MEDIUM |
| NaN loss during training | Detect NaN, stop training, suggest reducing learning rate | MEDIUM |
| Dataset has wrong format | Validate schema before training starts, show specific field errors | MEDIUM |
| Dataset has empty samples | Filter or skip with warning, do not crash | LOW |
| Model name typo | Catch HF 404, suggest similar model names | LOW |
| Disk full during checkpoint save | Detect, warn, attempt to save to alternative location | MEDIUM |

### 4.2 llama.cpp Failures

| Scenario | Expected Behavior | Risk Level |
|---|---|---|
| `git clone` fails (firewall/proxy) | Detect failure, suggest manual download, offer pre-built binary | HIGH |
| CMake not installed | Detect, show platform-specific install instructions | HIGH |
| C++ compiler not found | Detect, show platform-specific install instructions | HIGH |
| CUDA toolkit version mismatch during build | Detect, suggest matching version or CPU build | HIGH |
| Build succeeds but binary segfaults | Detect crash, suggest rebuild with different flags | MEDIUM |
| `convert_hf_to_gguf.py` fails for unsupported architecture | Catch error, list supported architectures | MEDIUM |
| Quantization produces corrupt GGUF | Validate output file size/header, warn if suspicious | MEDIUM |
| Partial GGUF on disk after interrupted quantization | Clean up partial files, detect on next run | MEDIUM |
| Multiple ForgeML processes attempt simultaneous llama.cpp build | Use file lock to prevent concurrent builds | LOW |
| llama.cpp repo has force-pushed (history rewrite) | Use specific release tags, not branch HEAD | LOW |

### 4.3 Serving Failures

| Scenario | Expected Behavior | Risk Level |
|---|---|---|
| Port 8080 already in use | Detect, suggest alternative port | MEDIUM |
| GGUF file corrupted | Validate before serving, show clear error | MEDIUM |
| Ollama not installed | Detect, show installation URL | LOW |
| Ollama version too old for GGUF format | Detect version, warn about compatibility | LOW |
| User sends very long prompt exceeding ctx_size | llama.cpp truncates, ForgeML should warn | LOW |

### 4.4 Config/Input Failures

| Scenario | Expected Behavior | Risk Level |
|---|---|---|
| YAML syntax error | Parse error with line number and column | HIGH |
| YAML has valid syntax but invalid schema | Validate against Pydantic, show specific field errors | HIGH |
| Config references nonexistent file paths | Validate all paths before starting any operation | MEDIUM |
| Config has conflicting options (e.g., DPO method with Unsloth backend) | Detect at config validation time, not at training time | MEDIUM |
| Config uses future/unsupported task type | Show supported types, suggest closest match | LOW |
| Config encoding issues (BOM, non-UTF-8) | Handle gracefully, warn about encoding | LOW |

---

## 5. Security Risks

### RISK-SEC1: YAML deserialization attacks [HIGH]

If **any** code path uses `yaml.load()` instead of `yaml.safe_load()`, arbitrary Python objects can be instantiated from YAML files. A malicious config file could execute arbitrary code.

```yaml
# Malicious YAML payload
model:
  base: !!python/object/apply:os.system ["rm -rf /"]
```

**The current codebase does not use YAML at all yet**, but this is a risk as the config system is built.

**Mitigation**:
- Use `yaml.safe_load()` exclusively. Never use `yaml.load()`.
- Add a ruff/lint rule to flag `yaml.load` usage
- Consider using `strictyaml` or Pydantic's YAML parsing for additional safety

### RISK-SEC2: Subprocess injection via user-supplied model names/paths [HIGH]

Several operations construct shell commands from user input:
- `git clone {repo_url}`
- `cmake --build {build_dir}`
- `ollama create {model_name} -f {modelfile_path}`
- `{llama_cli} --model {model_path} ...`

If model names or paths contain shell metacharacters, this is command injection.

Example: `forge serve ollama --name "mymodel; rm -rf /"` could be catastrophic if passed directly to a shell.

**Mitigation**:
- **Never** use `subprocess.Popen(cmd, shell=True)` -- always pass argument lists
- Validate model names against a strict regex (alphanumeric + hyphens + underscores only)
- Use `shlex.quote()` for any user input that must appear in shell commands
- Use `pathlib.Path` for all file paths (prevents path traversal)
- Sanitize all subprocess arguments

### RISK-SEC3: Untrusted model execution (pickle deserialization) [MEDIUM]

HuggingFace models may contain pickle-serialized files that execute arbitrary code on load. While this is a known risk in the ML community, ForgeML should not make it worse.

**Mitigation**:
- Default to SafeTensors format when available
- Warn users when loading `.bin` (pickle) model files
- Never auto-download and execute models without user confirmation
- Document the risk in user-facing documentation

### RISK-SEC4: llama.cpp auto-clone executes untrusted build scripts [MEDIUM]

Auto-cloning llama.cpp from GitHub and running `cmake --build` executes whatever code is in the repository's `CMakeLists.txt`. If the clone URL is ever modified (supply chain attack) or if a malicious fork is used, arbitrary code runs with user privileges.

**Mitigation**:
- Hardcode the official llama.cpp repo URL (do not accept user-specified repos for auto-build)
- Verify git commit hash after clone against known-good hashes
- Pin to specific release tags
- Consider using GitHub release binary downloads instead of building from source

### RISK-SEC5: API keys and tokens in config files and logs [MEDIUM]

Users may put HuggingFace tokens, API keys, or other secrets in config YAML files. These should never be:
- Logged to MLflow/TensorBoard
- Included in auto-generated model cards
- Committed to git (if config is in the repo)

**Mitigation**:
- Never store secrets in config files -- use environment variables (`HF_TOKEN`, etc.)
- Implement secret scrubbing in log output
- Add `.forgeml/` to `.gitignore` template
- Warn if config file contains fields that look like tokens/keys

### RISK-SEC6: Temporary file exposure [LOW]

Training and conversion create temporary files (checkpoints, partial GGUFs, merged models). These may contain sensitive fine-tuning data or proprietary model weights.

**Mitigation**:
- Use `tempfile.mkdtemp()` with appropriate permissions
- Clean up temporary files on completion and on failure
- Document where temporary files are stored

---

## 6. Alternative Approaches

### ALT-1: Stay with Click instead of migrating to Typer

**Recommendation: Stay with Click.**

Rationale:
- Click is already a dependency and in use
- Click is more mature and better documented
- Typer is a thin wrapper that adds type-annotation convenience but limits advanced use
- `rich-click` provides the beautiful terminal output that Typer offers
- No migration cost
- Click's `CliRunner` testing is well-established

If the team strongly prefers Typer: just start fresh (the existing code is trivial).

### ALT-2: Use pre-built llama.cpp binaries instead of building from source

**Recommendation: Strongly consider this for Phase 1.**

Rationale:
- llama.cpp publishes pre-built binaries for Windows (CUDA, Vulkan, CPU), macOS (Metal, CPU), and Linux (CUDA, CPU) on their GitHub releases
- Eliminates the entire CMake/compiler/CUDA Toolkit build chain
- Dramatically reduces the complexity of llama.cpp integration
- Users who want custom builds can still set `llamacpp.path` to their own build

**Implementation**: Download the correct binary for the platform/GPU from GitHub releases. Cache in `~/.forgeml/llama.cpp/bin/`. Verify checksums.

**Tradeoff**: Binaries may not be optimized for the exact hardware. Custom builds can enable specific CUDA architectures. Offer build-from-source as an advanced option.

### ALT-3: TOML instead of YAML for config

**Recommendation: Stick with YAML.** TOML is simpler but cannot represent the nested config structures described in the design doc (deeply nested dictionaries, lists of objects). The ML community is deeply standardized on YAML (Axolotl, LLaMA-Factory, Kubernetes, Docker Compose all use YAML). YAML is the correct choice here.

### ALT-4: Defer monitoring to Phase 2

**Recommendation: Yes, defer MLflow. Keep TensorBoard only.**

Rationale:
- TensorBoard is already integrated into HuggingFace's `Trainer` -- zero extra work
- MLflow requires a separate setup step, tracking server configuration, and custom callback implementation
- Users care about training first, monitoring second
- TensorBoard logs can be imported into MLflow later

### ALT-5: Start with one backend (Unsloth) instead of two

**Recommendation: Yes, if scope must be cut.**

Rationale:
- Unsloth handles the primary use case (SFT + QLoRA on consumer GPUs)
- TRL's DPO is a Phase 2 feature in practice (most users fine-tune with SFT first, then align with DPO)
- Implementing one backend thoroughly (with good error handling, testing, and documentation) is better than two backends with rough edges
- The TRL backend shares enough infrastructure (HF Trainer, datasets, tokenizers) that adding it after Unsloth is straightforward

**Tradeoff**: Users without NVIDIA GPUs cannot train at all (Unsloth is NVIDIA-only). TRL works on CPU and MPS. Consider adding a minimal TRL SFT backend for non-NVIDIA users.

### ALT-6: Use llama-cpp-python instead of raw llama.cpp

**Not recommended.** The `llama-cpp-python` package provides Python bindings for inference but does not expose the conversion, quantization, or imatrix tools. ForgeML needs the full llama.cpp toolchain, not just inference. `llama-cpp-python` would only help with the `forge chat` command.

---

## 7. Testing Challenges

### RISK-TEST1: Cannot test training in CI without a GPU [CRITICAL]

Standard CI environments (GitHub Actions, GitLab CI) do not have GPUs. Unsloth requires a GPU. TRL can run on CPU but is extremely slow.

**Mitigation**:
- **Unit tests**: Mock the training backend entirely. Test config parsing, CLI argument handling, data loading, and result formatting without actually training.
- **Integration tests**: Run on a self-hosted runner with a GPU, or use a GPU CI service (GitHub Actions GPU runners, Modal, Lambda Cloud).
- **Smoke tests**: Run TRL SFT on CPU with a tiny model (GPT-2) and 10 samples. This takes ~30 seconds and validates the full pipeline.
- **Never test with real LLMs in CI**: Use `sshleifer/tiny-gpt2` or similar micro-models.

### RISK-TEST2: llama.cpp integration tests require building llama.cpp [HIGH]

Testing `forge convert gguf` and `forge serve llamacpp` requires a working llama.cpp installation. This is hard to provide in CI.

**Mitigation**:
- Mock the subprocess calls to llama.cpp tools
- Test the command construction (arguments, flags) without executing
- Maintain a small test GGUF file (~1 MB) in the test fixtures for serving tests
- Run full integration tests only on self-hosted runners with llama.cpp pre-built

### RISK-TEST3: HuggingFace API mocking [MEDIUM]

Tests should not download real models or datasets from HuggingFace Hub. But `datasets.load_dataset()` and `transformers.AutoModelForCausalLM.from_pretrained()` are deeply integrated into the code paths.

**Mitigation**:
- Use `unittest.mock.patch` to mock HF Hub API calls
- Create small local test datasets (JSONL files with 10-20 samples)
- Use `monkeypatch` to redirect `HF_HOME` to a test fixture directory
- Use `responses` or `httpx.MockTransport` to mock HTTP calls

### RISK-TEST4: Testing the config system requires many edge cases [MEDIUM]

YAML config validation has a large surface area:
- Valid configs for each task type
- Invalid field values (negative learning rate, batch_size=0)
- Missing required fields
- Extra unknown fields (should these be warnings or errors?)
- Type coercion (string "3" vs integer 3, "true" vs boolean True)
- Path validation (relative vs absolute, existing vs non-existing)

**Mitigation**:
- Use Pydantic -- it handles most of this automatically
- Write parameterized tests (`@pytest.mark.parametrize`) for config validation
- Maintain a directory of valid and invalid test config files

### Suggested Test Strategy

```
tests/
  unit/
    test_config.py          # Config parsing and validation
    test_task_types.py      # Task type registry and validation
    test_hardware.py        # Hardware detection (mocked)
    test_cli_commands.py    # CLI argument parsing (no execution)
  integration/
    test_training_cpu.py    # TRL SFT on tiny-gpt2 (CPU, slow)
    test_gguf_convert.py    # Mock subprocess, test args
    test_datasets.py        # Local test datasets
  fixtures/
    configs/
      valid_chat.yaml
      valid_instruction.yaml
      valid_dpo.yaml
      invalid_missing_model.yaml
      invalid_bad_lr.yaml
    datasets/
      tiny_chat.jsonl       # 10 ChatML samples
      tiny_alpaca.jsonl     # 10 Alpaca samples
      tiny_dpo.jsonl        # 10 DPO pairs
    models/
      tiny_test.gguf        # Minimal GGUF for serve tests (~1 MB)
```

---

## 8. What Could Break Existing Functionality

### BREAK-1: Click-to-Typer migration breaks the entry point [HIGH]

The current entry point is `forgeml = "forgeml.cli:main"` where `main` is a Click group. Changing to Typer changes the `main` object type. If any external tooling or script references `forgeml.cli:main`, it breaks.

**Current tests use `click.testing.CliRunner`** -- these will fail immediately after migration.

**Mitigation**: If migrating, rewrite tests simultaneously. Do not leave the repo in a broken state between commits.

### BREAK-2: Package restructuring moves existing files [MEDIUM]

The design document shows source code in `src/forgeml/cli/` (directory) but the current code is at `src/forgeml/cli.py` (file). Converting from a file to a package requires:
- Renaming `cli.py` to `cli/__init__.py`
- Updating all imports
- Updating pyproject.toml entry point if the callable path changes

**Mitigation**: Do this in a single commit with all imports and entry points updated atomically.

### BREAK-3: pyproject.toml dependency changes may break existing installs [LOW]

Adding `typer` and removing/changing `click` in dependencies will cause reinstall issues for anyone who has already `pip install -e .`'d the package.

**Mitigation**: Document in PR/commit: "Run `pip install -e '.[dev]'` after pulling this change."

---

## 9. Recommended Scope Reductions

### Phase 1a (Weeks 1-2): Foundation + Training -- MUST HAVE

Deliver a working CLI that can fine-tune a model end-to-end on a single GPU.

- [ ] Keep Click (do not migrate to Typer) or start fresh with Typer -- decide once
- [ ] Config system: Pydantic models + YAML loading (no JSON Schema, no templates, no inheritance)
- [ ] Task types: `text/chat` and `text/instruction` only (as simple strings, not a taxonomy system)
- [ ] Hardware detection: NVIDIA only (torch.cuda), detect VRAM, recommend batch size
- [ ] Unsloth backend: SFT + QLoRA (one backend, done well)
- [ ] HF datasets: load from Hub or local JSONL (no format auto-detection)
- [ ] Monitoring: TensorBoard only (comes free with HF Trainer)
- [ ] Commands: `forge train llm`, `forge hardware`, `forge init` (generate config template)
- [ ] Error handling: OOM, missing dependencies, network failures

### Phase 1b (Weeks 3-4): llama.cpp + Serving -- SHOULD HAVE

Build on the working training pipeline to add conversion and serving.

- [ ] llama.cpp integration: use pre-built binaries (no auto-build from source)
- [ ] `forge convert gguf`: basic HF-to-GGUF conversion
- [ ] `forge convert quantize`: single quant type at a time (no batch)
- [ ] `forge serve llamacpp`: launch llama.cpp server
- [ ] `forge chat`: basic interactive chat with GGUF model
- [ ] `forge serve ollama`: Modelfile generation + registration

### Deferred to Phase 2: NICE TO HAVE

- [ ] TRL backend (SFT + DPO)
- [ ] MLflow monitoring
- [ ] imatrix generation
- [ ] Batch quantization
- [ ] JSON Schema generation for configs
- [ ] Config templates and inheritance
- [ ] Full task taxonomy system
- [ ] Format auto-detection
- [ ] Build llama.cpp from source (offer as advanced option)
- [ ] Cross-platform GPU detection (AMD, MPS)

---

## 10. What Could Go Wrong Checklist

Use this as a pre-flight check before shipping each component.

### Pre-Implementation

- [ ] Have you verified the exact dependency versions work together? (torch + unsloth + transformers + bitsandbytes + peft + accelerate)
- [ ] Have you tested the dependency install on a clean virtual environment?
- [ ] Have you verified the entry point name (`forge` vs `forgeml`) is available?
- [ ] Is there a `forge` package already on PyPI that conflicts?

### Config System

- [ ] Does `yaml.safe_load()` handle all config features needed? (No custom tags required?)
- [ ] Are all Pydantic models tested with valid AND invalid inputs?
- [ ] Do path fields validate that files/directories actually exist?
- [ ] Are there sensible defaults for every optional field?
- [ ] Does config validation run BEFORE any expensive operation (model download, training)?
- [ ] Are error messages specific? ("field 'learning_rate' must be positive, got -0.001" not "validation error")

### Training

- [ ] What happens when training is interrupted (Ctrl+C)? Is the last checkpoint saved?
- [ ] What happens on OOM? Is the error message actionable?
- [ ] What happens when loss goes to NaN? Is training stopped with a useful message?
- [ ] What happens when the dataset is empty or has fewer samples than the batch size?
- [ ] What happens when the model is too large for the GPU?
- [ ] What happens when HuggingFace Hub is down or rate-limited?
- [ ] Are gated models (Llama 3.1, Gemma) handled with clear token-required messages?
- [ ] Does gradient checkpointing work correctly with the LoRA configuration?
- [ ] Are checkpoints saved frequently enough to survive crashes?
- [ ] Is the LoRA merge step tested? Does it handle OOM separately from training?
- [ ] Does the output directory get created if it does not exist?

### llama.cpp Integration

- [ ] What happens when `git` is not installed?
- [ ] What happens when the clone URL is unreachable (firewall, proxy)?
- [ ] What happens when CMake is not installed? (If building from source)
- [ ] What happens when no C++ compiler is found? (If building from source)
- [ ] What happens when the CUDA toolkit version does not match? (If building from source)
- [ ] Are pre-built binaries available for the user's platform?
- [ ] What happens when `convert_hf_to_gguf.py` fails for an unsupported model architecture?
- [ ] What happens when disk space runs out during GGUF conversion?
- [ ] What happens when the output GGUF is corrupt? Is there validation?
- [ ] What happens when multiple forge processes try to use/build llama.cpp simultaneously?

### Quantization

- [ ] What happens when the input GGUF is corrupt or wrong format?
- [ ] What happens when disk space runs out during quantization?
- [ ] What happens when quantization is interrupted? Is the partial file cleaned up?
- [ ] Is the output file size reasonable for the quant type? (Sanity check)
- [ ] Does imatrix generation OOM on low-RAM systems?

### Serving

- [ ] What happens when the port is already in use?
- [ ] What happens when the GGUF file does not exist?
- [ ] What happens when Ollama is not installed?
- [ ] What happens when `ollama create` fails?
- [ ] Does the llama.cpp server process get cleaned up when `forge` exits?
- [ ] Is there a health check to verify the server started successfully?

### Security

- [ ] Is `yaml.safe_load()` used everywhere? Search for `yaml.load(` with no `Loader=SafeLoader`.
- [ ] Are all subprocess calls using argument lists (not `shell=True`)?
- [ ] Are user-supplied model names/paths sanitized before use in subprocess calls?
- [ ] Are API keys and tokens excluded from logs?
- [ ] Are temporary files created with secure permissions?

### Cross-Platform

- [ ] Does the CLI work on Windows (native, not WSL)?
- [ ] Do file paths use `pathlib.Path` (not string concatenation with `/`)?
- [ ] Do subprocess calls work on Windows (no Unix-specific commands like `nproc`)?
- [ ] Are line endings handled correctly in config files (CRLF vs LF)?
- [ ] Does the `~/.forgeml/` directory work on Windows (`%USERPROFILE%\.forgeml\`)?

---

## Summary of Risk Ratings

### Critical (Must Address Before Starting)

| ID | Risk | Mitigation |
|---|---|---|
| RISK-S1 | Phase 1 overscoped by 2-3x | Split into Phase 1a/1b, cut TRL, cut MLflow, cut imatrix |
| RISK-T1 | Unsloth CUDA compatibility | Pin versions, validate at startup, fallback to TRL |
| RISK-T2 | llama.cpp build on Windows | Use pre-built binaries, defer source build |
| RISK-T3 | Dependency conflict hell | Pin exact versions, test in clean venvs |
| RISK-TEST1 | Cannot test training in CI | Mock backends, use tiny models, GPU runner for integration |

### High (Must Have Mitigation Plan)

| ID | Risk | Mitigation |
|---|---|---|
| RISK-S2 | Hidden inter-component dependencies | Config + llama.cpp manager in Week 1 |
| RISK-S3 | No existing infrastructure | Acknowledge greenfield, adjust timeline |
| RISK-T4 | VRAM estimation and OOM | Dry-run mode, OOM catch, frequent checkpoints |
| RISK-T5 | Cross-platform GPU detection | Use torch.cuda as primary, nvidia-smi as fallback |
| RISK-T6 | HF Hub rate limiting / network failures | Validate token, check disk space, progress bars |
| RISK-D1 | Click-to-Typer migration churn | Stay with Click or start fresh (do not "migrate") |
| RISK-D2 | Over-engineered config system | Pydantic only, defer JSON Schema |
| RISK-SEC1 | YAML deserialization attacks | Use yaml.safe_load() exclusively |
| RISK-SEC2 | Subprocess injection | Never use shell=True, validate inputs |
| RISK-TEST2 | llama.cpp testing without building | Mock subprocesses, test arg construction |
| BREAK-1 | Entry point breaks on CLI migration | Rewrite tests atomically |

### Medium (Should Address)

| ID | Risk | Mitigation |
|---|---|---|
| RISK-S4 | Over-designed for Phase 4 | Build only Phase 1 interfaces |
| RISK-T7 | Python version matrix | Cap at < 3.13, test 3.10-3.12 |
| RISK-T8 | Large file handling | Disk space checks, atomic writes, cleanup |
| RISK-T9 | convert_hf_to_gguf.py moving target | Pin to release tags, test 3 architectures |
| RISK-T10 | MLflow complexity | Defer to Phase 2, use TensorBoard only |
| RISK-D3 | Premature backend abstraction | Concrete classes first, extract interface later |
| RISK-D4 | Full taxonomy not needed | Hardcode 3 task types for Phase 1 |
| RISK-SEC3 | Untrusted model pickle execution | Default to SafeTensors, warn on .bin |
| RISK-SEC4 | Auto-clone executes untrusted build scripts | Use release binaries, verify hashes |
| RISK-SEC5 | API keys in config/logs | Environment variables, secret scrubbing |
| RISK-TEST3 | HF API mocking | Mock HTTP calls, use local fixtures |
| RISK-TEST4 | Config edge cases | Parameterized Pydantic tests |
| BREAK-2 | Package restructuring | Single atomic commit |

### Low (Track and Monitor)

| ID | Risk | Mitigation |
|---|---|---|
| RISK-T11 | Ollama not installed | Check binary, show install URL |
| RISK-D5 | Entry point name conflict | Verify PyPI availability |
| RISK-SEC6 | Temporary file exposure | Use tempfile, clean up |
| BREAK-3 | Dependency changes break installs | Document reinstall step |

---

## Final Verdict

Phase 1 as currently scoped will **not ship in 4 weeks** at production quality. The design document is excellent as a long-term vision, but conflating vision with sprint scope is a recipe for a half-finished product with poor error handling, no tests, and platform-specific bugs.

**The single most important decision is: What NOT to build.**

The recommended approach is to split Phase 1 into 1a (training, 2 weeks) and 1b (llama.cpp + serving, 2 weeks), and defer TRL, MLflow, imatrix, batch quantization, full taxonomy, and source-building llama.cpp to Phase 2.

Ship something that works end-to-end for one user on one platform first. Then expand.
