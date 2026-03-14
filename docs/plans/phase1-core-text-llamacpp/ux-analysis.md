# Phase 1 UX Analysis: Core Text + llama.cpp

## Role: UX Analyst
## Scope: ForgeML Phase 1 (Weeks 1-4) -- CLI interaction design, user flows, output formatting, error handling

---

## Table of Contents

1. [Design Philosophy](#1-design-philosophy)
2. [Command Naming and Discoverability](#2-command-naming-and-discoverability)
3. [User Flow Diagrams](#3-user-flow-diagrams)
4. [forge init Experience](#4-forge-init-experience)
5. [forge hardware Experience](#5-forge-hardware-experience)
6. [forge train llm Experience](#6-forge-train-llm-experience)
7. [llama.cpp Integration UX (convert, quantize, imatrix)](#7-llamacpp-integration-ux)
8. [forge serve and forge chat Experience](#8-forge-serve-and-forge-chat-experience)
9. [Configuration UX](#9-configuration-ux)
10. [Rich Console Output Standards](#10-rich-console-output-standards)
11. [Error Handling UX](#11-error-handling-ux)
12. [Flag and Option Conventions](#12-flag-and-option-conventions)
13. [Accessibility Considerations](#13-accessibility-considerations)
14. [Suggested Component and Interaction Tests](#14-suggested-component-and-interaction-tests)
15. [Migration Notes: Click to Typer](#15-migration-notes-click-to-typer)
16. [Summary of Recommendations](#16-summary-of-recommendations)

---

## 1. Design Philosophy

ForgeML's CLI must embody three user-centered principles:

**Progressive disclosure.** A new user runs `forge init`, gets a working config, runs `forge train llm`, and has a model. They never see imatrix flags, tensor overrides, or NUMA settings until they need them. Defaults must be production-quality, not placeholder.

**Predictable consistency.** Every command follows the same structural pattern: verb-noun, same flag naming style, same output layout, same exit code semantics. A user who has used `forge train llm` can predict the shape of `forge convert gguf` without reading docs.

**Actionable feedback.** Every error message tells the user what went wrong, why, and exactly what to do about it. Every long operation shows progress. Every completed operation shows a summary of what happened and what to do next.

### Benchmark CLI tools for inspiration

The following established CLIs inform specific recommendations:

| Tool | What to learn from it |
|---|---|
| **ollama** | Minimal command surface (`run`, `pull`, `list`), instant usability, model name as primary arg |
| **huggingface-cli** | `login`, `download`, `upload` -- clear verbs, good progress bars, auth flow |
| **uv** (Python packaging) | Exceptional speed feedback, colored output, minimal required args |
| **docker** | Verb-noun hierarchy (`docker container ls`), consistent `--format` flag |
| **gh** (GitHub CLI) | Interactive prompts when args missing, `--json` for scripting, excellent help text |
| **ruff** | Fast feedback, auto-fix suggestions, colored diagnostics |

---

## 2. Command Naming and Discoverability

### 2.1 Phase 1 Command Hierarchy

```
forge                              (root -- show help + quick-start hint)
  init                             (scaffold a project)
  train
    llm                            (LLM fine-tuning)
  convert
    gguf                           (HF -> GGUF)
    quantize                       (GGUF quantization)
    imatrix                        (importance matrix generation)
  serve
    llamacpp                       (llama.cpp OpenAI-compat server)
    ollama                         (Ollama Modelfile + registration)
  chat                             (interactive GGUF chat)
  hardware                         (detect + recommend)
```

### 2.2 Naming Recommendations

**Use `forge` not `forgeml` as the CLI entry point.** The current `pyproject.toml` registers `forgeml` as the script entry point. This is 7 characters; `forge` is 5. Every CLI invocation saves 2 keystrokes across potentially thousands of uses. Additionally, the design doc consistently uses `forge` everywhere. Register both `forge` and `forgeml` but promote `forge` as primary.

```toml
# pyproject.toml
[project.scripts]
forge = "forgeml.cli:app"
forgeml = "forgeml.cli:app"  # backward compat alias
```

**Verb-noun hierarchy is correct.** The design doc's `forge train llm`, `forge convert gguf`, `forge serve llamacpp` pattern is the right call. It groups related operations and scales when new modalities arrive in later phases. Each second-level subcommand reads as a sentence: "forge, train an llm" / "forge, convert to gguf."

**`forge chat` should be top-level.** Chat is the most frequent post-training interaction. Burying it under `forge serve` or requiring subcommands would add friction. Keeping it top-level (matching ollama's `ollama run`) is correct.

**`forge hardware` should be top-level.** It is a diagnostic command, not a subcommand of anything. Users run it once before training to understand their environment. Top-level is correct.

### 2.3 Help Text Structure

The root `forge --help` output must serve two audiences: first-time users and returning users looking up a subcommand.

```
 ForgeML -- Universal ML & LLM Training Toolkit

 Usage: forge [OPTIONS] COMMAND [ARGS]...

 Quick start:
   forge init my-project --template text/chat
   forge train llm --config forge.yaml
   forge convert gguf --model ./models/merged
   forge chat --model ./models/gguf/model-q4_k_m.gguf

 Commands:
   init        Scaffold a new training project
   train       Train or fine-tune models
   convert     Convert models between formats (GGUF, quantize, imatrix)
   serve       Serve models via llama.cpp or Ollama
   chat        Interactive chat with a GGUF model
   hardware    Detect hardware and get training recommendations

 Options:
   --version   Show version and exit
   --verbose   Enable debug logging
   --no-color  Disable colored output
   --help      Show this message and exit

 Run 'forge COMMAND --help' for details on a specific command.
```

Key points:
- Quick-start block at the top with a copy-pasteable 4-command happy path
- Command descriptions are imperative verbs, under 60 characters
- Global options include `--no-color` (accessibility) and `--verbose` (debugging)

### 2.4 Subcommand Help Text

Each subcommand should show its own quick-start, required vs optional flags, and environment requirements.

```
 forge train llm -- Fine-tune a large language model

 Usage: forge train llm [OPTIONS]

 Example:
   forge train llm --config forge.yaml
   forge train llm --model meta-llama/Llama-3.1-8B-Instruct \
                    --dataset my-data.jsonl --task chat

 Required (one of):
   -c, --config PATH         Training config YAML file
   -m, --model TEXT          Base model name or path (if no config)

 Common options:
   -d, --dataset TEXT        Dataset name/path (overrides config)
   -t, --task TEXT           Task type: chat, instruction, completion, code,
                             dpo [default: chat]
   -b, --backend TEXT        Backend: unsloth, trl [default: auto]
   -o, --output-dir PATH     Output directory [default: ./models/checkpoints]
       --resume PATH         Resume from checkpoint

 Training overrides:
       --epochs INT          Number of training epochs
       --batch-size INT      Per-device batch size
       --lr FLOAT            Learning rate
       --lora-rank INT       LoRA rank (0 to disable LoRA)
       --quant TEXT           Quantization: 4bit, 8bit, none [default: 4bit]

 Monitoring:
       --tensorboard         Launch TensorBoard [default: enabled]
       --mlflow              Log to MLflow [default: enabled]
       --no-monitor          Disable all monitoring

 Options:
       --dry-run             Validate config and estimate resources, don't train
       --verbose             Enable debug logging
       --help                Show this message and exit

 Requires: torch, transformers (install: pip install forgeml[torch])
```

---

## 3. User Flow Diagrams

### 3.1 Happy Path: Zero to Served Model

This is the primary user journey for Phase 1. A user with a dataset fine-tunes an LLM, quantizes it, and serves it through Ollama.

```
                         ZERO-TO-SERVED MODEL FLOW
  ========================================================================

  [User has dataset]
        |
        v
  +----------------+     Interactive prompts      +---------------------+
  | forge init     | --------------------------->  | Project scaffolded  |
  | my-project     |   - Pick template            | forge.yaml created  |
  | --template     |   - Configure model          | data/ directory     |
  |   text/chat    |   - Set dataset path         | models/ directory   |
  +----------------+                               +---------------------+
        |                                                   |
        v                                                   v
  +-------------------+                            +-------------------+
  | forge hardware    |  <--- Run this first       | Edit forge.yaml   |
  |                   |       to see what you      | (or use defaults) |
  |  Shows: GPU,VRAM, |       can train            |                   |
  |  recommendations  |                            +-------------------+
  +-------------------+                                     |
        |                                                   |
        +--------------------------+------------------------+
                                   |
                                   v
                          +------------------+
                          | forge train llm  |     Long-running operation
                          | --config         |     Progress: loss, lr, ETA
                          |   forge.yaml     |     Checkpoints saved
                          +------------------+
                                   |
                          Success: merged model at ./models/merged/
                                   |
                                   v
                          +------------------+
                          | forge convert    |     ~2-10 min depending
                          |   gguf           |     on model size
                          | --model          |
                          |  ./models/merged |     Progress bar: tensor
                          +------------------+     conversion
                                   |
                          Output: ./models/gguf/model-f16.gguf
                                   |
              +--------------------+--------------------+
              |                                         |
              v                                         v
   +-----------------------+              +-------------------------+
   | forge convert         |              | forge convert quantize  |
   |   imatrix             |              |   (without imatrix)     |
   | --model f16.gguf      |              | --input f16.gguf        |
   | --dataset auto        |              | --quant q4_k_m          |
   +-----------------------+              +-------------------------+
              |                                         |
              v                                         |
   +-----------------------+                            |
   | forge convert         |                            |
   |   quantize            |                            |
   | --input f16.gguf      |                            |
   | --quant q4_k_m        |                            |
   | --imatrix imatrix.dat |                            |
   +-----------------------+                            |
              |                                         |
              +--------------------+--------------------+
                                   |
                          Output: model-q4_k_m.gguf
                                   |
              +--------------------+--------------------+
              |                                         |
              v                                         v
   +-----------------------+              +-------------------------+
   | forge serve ollama    |              | forge serve llamacpp    |
   | --model q4_k_m.gguf   |              | --model q4_k_m.gguf    |
   | --name my-chatbot     |              | --port 8080            |
   +-----------------------+              +-------------------------+
              |                                         |
              v                                         v
   +-----------------------+              +-------------------------+
   | forge chat            |              | curl localhost:8080     |
   |  (uses ollama)        |              |   /v1/chat/completions  |
   | OR                    |              +-------------------------+
   | forge chat            |
   | --model q4_k_m.gguf   |
   +-----------------------+
```

### 3.2 Minimal Path: Config-Free Quick Start

For users who want to try ForgeML with minimum ceremony:

```
  MINIMAL PATH (no forge.yaml needed)
  ===================================

  forge train llm \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --dataset tatsu-lab/alpaca \
    --task instruction

         |
         v  (auto-detects hardware, picks backend,
             selects QLoRA settings, creates output dirs)
         |
         v
  Training begins with sensible defaults...
         |
         v
  forge convert gguf --model ./models/merged
         |
         v
  forge chat --model ./models/gguf/model-f16.gguf
```

This path requires exactly 3 commands. No init, no config file, no hardware check. All decisions are auto-detected. This path must work for the "impatient expert" persona.

### 3.3 Flow: llama.cpp First-Time Auto-Installation

```
  LLAMA.CPP AUTO-INSTALL FLOW
  ============================

  User runs: forge convert gguf --model ./models/merged
         |
         v
  +---------------------------+
  | Check: is llama.cpp       |   Looks at ~/.forgeml/llama.cpp/
  | installed?                |
  +---------------------------+
         |
     No  |  Yes --> proceed to conversion
         v
  +---------------------------+
  | Display notice:           |
  |                           |
  | "llama.cpp not found.     |
  |  ForgeML will clone and   |
  |  build it automatically." |
  |                           |
  | Detected: NVIDIA GPU      |
  | Backend: CUDA             |
  | Location: ~/.forgeml/     |
  |           llama.cpp/      |
  |                           |
  | Proceed? [Y/n]            |
  +---------------------------+
         |
     Y   |   n --> Show manual install instructions, exit(1)
         v
  +---------------------------+
  | Clone llama.cpp           |   Progress: git clone with bar
  | (from GitHub)             |   ~30 seconds
  +---------------------------+
         |
         v
  +---------------------------+
  | Detect build deps         |   Check: cmake, make/ninja, gcc/clang
  | (cmake, compiler, etc.)   |   CUDA toolkit version
  +---------------------------+
         |
     Missing deps?
         |
     Yes --> Show: "Missing: cmake. Install with: apt install cmake"
     |       exit(1) with specific package manager command
     |
     No
         |
         v
  +---------------------------+
  | Build llama.cpp           |   Progress: cmake + compile output
  | cmake -B build ...        |   Spinner with elapsed time
  | cmake --build build       |   ~1-5 minutes
  +---------------------------+
         |
     Build fails?
         |
     Yes --> Show build log path, common fix suggestions
     |       "Build failed. Log: ~/.forgeml/llama.cpp/build.log"
     |       "Common fixes:"
     |       "  - CUDA: Install CUDA toolkit >= 11.8"
     |       "  - macOS: xcode-select --install"
     |       exit(1)
     |
     No
         |
         v
  +---------------------------+
  | Verify binaries           |   Check each required binary exists
  | llama-quantize            |   and is executable
  | llama-cli                 |
  | llama-server              |
  | convert_hf_to_gguf.py     |
  +---------------------------+
         |
         v
  +---------------------------+
  | "llama.cpp installed       |
  |  successfully."           |
  | "Backend: CUDA 12.4"     |
  | "Binaries: 9 available"  |
  +---------------------------+
         |
         v
  Continue to original command (GGUF conversion)
```

### 3.4 Flow: Batch Quantization

```
  BATCH QUANTIZATION FLOW
  ========================

  forge convert quantize \
    --input ./models/gguf/model-f16.gguf \
    --output-dir ./models/gguf/ \
    --quant q4_k_m,q5_k_m,q8_0

         |
         v
  +-----------------------------------+
  | Validate input GGUF exists        |
  | Parse quant types                 |
  | Calculate estimated output sizes  |
  | Check disk space                  |
  +-----------------------------------+
         |
         v
  +-----------------------------------+
  | Quantization Plan:                |
  |                                   |
  | Input: model-f16.gguf (13.5 GB)  |
  |                                   |
  |  #  Quant     Est. Size  Status   |
  |  1  q4_k_m    4.1 GB     pending  |
  |  2  q5_k_m    4.8 GB     pending  |
  |  3  q8_0      7.5 GB     pending  |
  |                                   |
  | Total disk needed: ~16.4 GB      |
  | Available: 127.3 GB              |
  +-----------------------------------+
         |
         v  (for each quant type sequentially)
  +-----------------------------------+
  | Quantizing [1/3] q4_k_m...       |
  | [==============        ] 67%      |
  | Speed: 142 MB/s  ETA: 0:32       |
  +-----------------------------------+
         |
         v (on completion of each)
  +-----------------------------------+
  | [1/3] q4_k_m  done  4.07 GB      |
  |       -> model-q4_k_m.gguf       |
  |                                   |
  | Quantizing [2/3] q5_k_m...       |
  | [======                ] 31%      |
  +-----------------------------------+
         |
         v (after all complete)
  +-----------------------------------+
  | Quantization Complete             |
  |                                   |
  | File                    Size      |
  | model-q4_k_m.gguf      4.07 GB   |
  | model-q5_k_m.gguf      4.82 GB   |
  | model-q8_0.gguf        7.48 GB   |
  |                                   |
  | Next steps:                       |
  |  forge chat --model ...q4_k_m    |
  |  forge serve ollama --model ...   |
  |  forge eval gguf-compare ...      |
  +-----------------------------------+
```

---

## 4. forge init Experience

### 4.1 Interactive Mode (default)

When the user runs `forge init` without `--template`, launch an interactive wizard using Rich prompts.

```
$ forge init my-chatbot

  Initializing ForgeML project: my-chatbot

  ? What type of model are you training?

    Text / LLM
      > Chat (multi-turn conversational)      <-- arrow-key selection
        Instruction (single-turn Q&A)
        Completion (continued pretraining)
        Code generation
        DPO (preference optimization)

  ? Base model:
    > meta-llama/Llama-3.1-8B-Instruct       <-- type-ahead search
      (or enter a custom HuggingFace model ID)

  ? Dataset source:
    > HuggingFace Hub dataset name
      Local file (JSONL, CSV, Parquet)
      I'll add this later

  ? Dataset: tatsu-lab/alpaca

  Detecting hardware...
    GPU: NVIDIA RTX 4090 (24 GB VRAM)
    Recommended: QLoRA 4-bit, batch_size=4, seq_length=4096

  Creating project...

    my-chatbot/
      forge.yaml           Training configuration
      data/                Dataset directory
      models/              Output models directory
      configs/             Additional config templates
      .gitignore           Git ignore patterns

  Done! Next steps:

    cd my-chatbot
    forge train llm --config forge.yaml

    To check hardware recommendations:
      forge hardware

    To customize training:
      Edit forge.yaml (auto-generated with your selections)
```

### 4.2 Non-Interactive Mode

For scripting and CI/CD, all init options must be passable as flags:

```bash
forge init my-chatbot \
  --template text/chat \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --dataset tatsu-lab/alpaca \
  --no-interactive
```

### 4.3 Template Selection UX

Templates should be discoverable:

```bash
# List all available templates
forge init --list-templates

  Available templates:

  Text / LLM:
    text/chat           Multi-turn conversational fine-tuning
    text/instruction    Single-turn instruction-following
    text/completion     Continued pretraining / causal LM
    text/code           Code generation fine-tuning
    text/dpo            Direct Preference Optimization

  (More templates available in later releases)
```

### 4.4 Generated forge.yaml

The generated config file must be heavily commented to serve as documentation:

```yaml
# ForgeML Training Configuration
# Generated by: forge init --template text/chat
# Docs: https://forgeml.dev/config

# --- Task Definition ---
task:
  type: "text/chat"          # Task type (determines data format + backend)
  format: "chatml"           # Chat format: chatml, sharegpt, openai, llama3

# --- Model ---
model:
  base: "meta-llama/Llama-3.1-8B-Instruct"  # HuggingFace model ID or local path

# --- Dataset ---
dataset:
  source: "tatsu-lab/alpaca"      # HF dataset name, local path, or URL
  split: "train"
  validation_split: 0.05          # Hold out 5% for validation
  # max_samples: 1000             # Uncomment to limit dataset size (for testing)

# --- Training ---
training:
  backend: "auto"                 # auto | unsloth | trl (auto picks best for your GPU)
  method: "sft"                   # sft | dpo (based on task type)

  # LoRA Configuration (recommended for fine-tuning)
  lora:
    enabled: true
    rank: 32                      # Higher = more capacity, more VRAM
    alpha: 64
    dropout: 0.05

  # Training hyperparameters
  quantization: "4bit"            # 4bit | 8bit | none
  epochs: 3
  batch_size: 4                   # Reduce if CUDA OOM
  gradient_accumulation_steps: 4  # Effective batch = batch_size * grad_accum
  learning_rate: 2.0e-4
  lr_scheduler: "cosine"
  warmup_ratio: 0.03
  max_seq_length: 4096
  gradient_checkpointing: true    # Saves VRAM at ~20% speed cost

# --- Output ---
output:
  dir: "./models/checkpoints"
  merge_lora: true                # Merge adapter into base model after training
  merged_dir: "./models/merged"

# --- Monitoring (enabled by default) ---
monitoring:
  tensorboard: true               # Logs to ./runs/
  mlflow: true                    # Logs to ./mlruns/
  # wandb: false                  # Uncomment to enable Weights & Biases
```

### 4.5 Recommendations for forge init

1. **Default to interactive mode** when stdin is a TTY. Fall back to non-interactive with defaults when piped or in CI.
2. **Always show the "Next steps" block** -- never leave the user wondering what to do after scaffolding.
3. **Run hardware detection during init** to pre-populate sensible training hyperparameters (batch size, quantization, LoRA rank) in the generated config.
4. **Include a `.gitignore`** in the scaffolded project that ignores `models/`, `runs/`, `mlruns/`, `*.gguf`, and `*.dat` files by default.
5. **Template names must match the task taxonomy.** If the taxonomy says `text/chat`, the template name is `text/chat`, not `llm-chat` or `chat-template`.

---

## 5. forge hardware Experience

### 5.1 Default Output

```
$ forge hardware

  System Hardware
  ===============

  CPU:   AMD Ryzen 9 7950X (16 cores / 32 threads)
  RAM:   64 GB DDR5
  OS:    Ubuntu 22.04 (Linux 6.5)

  GPU #0: NVIDIA RTX 4090
    VRAM:           24 GB GDDR6X
    CUDA Version:   12.4
    Compute Cap:    8.9
    Driver:         550.54.15

  Disk:  512 GB free (NVMe SSD)

  Training Recommendations
  ========================

  Task           Max Model   Backend    Quant   Batch  Seq Len
  text/chat      13B         unsloth    4bit    4      4096
  text/dpo       7B          trl        4bit    2      2048
  text/instruct  13B         unsloth    4bit    4      4096

  GGUF Inference (llama.cpp)
  ==========================

  Quant      Max Model   Context   Est. Speed
  q4_k_m     13B         8192      ~45 tok/s
  q8_0       7B          4096      ~30 tok/s
  f16        7B          2048      ~15 tok/s

  Tips:
    - Your GPU supports flash attention (recommended: enabled)
    - 24 GB VRAM is excellent for 7-13B model fine-tuning
    - Use --task <type> for task-specific recommendations
```

### 5.2 Task-Specific Mode

```
$ forge hardware --task text/chat --model meta-llama/Llama-3.1-8B-Instruct

  Hardware Check for: text/chat
  Model: meta-llama/Llama-3.1-8B-Instruct (8B params)

  GPU: NVIDIA RTX 4090 (24 GB VRAM)

  Estimated VRAM Usage:
    Model (4-bit QLoRA):    ~5.2 GB
    LoRA adapters (r=32):   ~0.3 GB
    Optimizer states:        ~1.2 GB
    Activations (bs=4):     ~6.8 GB
    KV cache:               ~2.1 GB
    Overhead:               ~1.0 GB
    --------------------------------
    Total estimated:        ~16.6 GB
    Available:               24.0 GB
    Headroom:                 7.4 GB    OK

  Recommended settings:
    backend: unsloth
    quantization: 4bit
    batch_size: 4
    gradient_accumulation_steps: 4
    max_seq_length: 4096
    gradient_checkpointing: true
    optimizer: adamw_8bit
```

### 5.3 Recommendations

1. **Color-code the headroom line**: green if > 20% free, yellow if 5-20%, red if < 5% with a warning.
2. **Show a "VRAM budget" bar** using Rich's bar chart capabilities for visual clarity.
3. **CPU-only users**: Detect absence of GPU and show a tailored message: "No GPU detected. ForgeML can train small models on CPU (slow). For LLM fine-tuning, a GPU with >= 8 GB VRAM is recommended."
4. **Apple Silicon**: Detect MPS and show Apple-specific recommendations (Metal backend for llama.cpp, MPS for PyTorch training).
5. **Multi-GPU**: Show each GPU in a table, and note whether distributed training is available.
6. **JSON output** for scripting: `forge hardware --json` should emit structured machine-readable output.

---

## 6. forge train llm Experience

### 6.1 Pre-Training Validation

Before any training begins, show a validation summary:

```
$ forge train llm --config forge.yaml

  Validating configuration...

  Task:       text/chat (SFT)
  Model:      meta-llama/Llama-3.1-8B-Instruct
  Dataset:    tatsu-lab/alpaca (52,002 samples)
  Backend:    unsloth (auto-selected for single GPU + QLoRA)
  Method:     SFT with QLoRA (4-bit, rank=32)

  Hardware:   NVIDIA RTX 4090 (24 GB VRAM)
  Est. VRAM:  ~16.6 GB / 24.0 GB (OK)
  Est. Time:  ~45 minutes (3 epochs)

  Output:     ./models/checkpoints/
  Monitoring: TensorBoard (./runs/) + MLflow (./mlruns/)

  Proceed? [Y/n]
```

This confirmation step is critical. Training is a long, resource-intensive operation. The user should see exactly what will happen before committing.

**Skip the prompt with `--yes` or `-y` flag** for scripting/automation.

### 6.2 Model Download Phase

If the model is not cached locally, show download progress:

```
  Downloading model: meta-llama/Llama-3.1-8B-Instruct

  Downloading shards:  [3/4]
  [===============================     ] 78%  4.2 GB / 5.4 GB  12.3 MB/s  ETA 0:01:38

  Downloading tokenizer... done
  Downloading config... done
```

### 6.3 Training Progress Display

The training display is the most important UX element. Users stare at this for minutes to hours.

```
  Training: text/chat SFT (unsloth)
  Model: meta-llama/Llama-3.1-8B-Instruct | QLoRA 4-bit r=32
  ================================================================

  Epoch 1/3
  [========================            ] 67%  Step 2,450/3,656

  Loss:        1.2847  (avg: 1.4123)
  Learn Rate:  1.87e-4
  Grad Norm:   0.342
  Tokens/sec:  3,842
  GPU Memory:  16.2 / 24.0 GB (67%)
  Speed:       2.14 steps/s
  Elapsed:     00:19:04
  ETA:         00:09:22

  Recent loss trend: 1.68 -> 1.52 -> 1.41 -> 1.35 -> 1.28 (improving)

  Checkpoints saved: 2 (latest: step-2000)
```

Key design decisions:

1. **Single-screen layout, no scrolling.** Use Rich's Live display to update in place. Terminal scrollback should not fill with thousands of step logs.
2. **Progress bar shows steps within epoch**, not total steps across all epochs. Show epoch X/Y above the bar.
3. **Loss trend line** -- show last 5 logged loss values in a horizontal mini-trend. This tells the user at a glance whether training is converging.
4. **GPU memory** as both absolute and percentage. Red if > 90%.
5. **Tokens/sec** is the throughput metric ML practitioners care about.
6. **ETA** based on exponential moving average of step times, not simple linear extrapolation.

### 6.4 Checkpoint Notifications

When a checkpoint is saved, show a brief non-blocking notification that does not disrupt the main display:

```
  Checkpoint saved: ./models/checkpoints/step-2000/
```

### 6.5 Epoch Boundary Summary

At the end of each epoch, print a summary block:

```
  Epoch 1/3 Complete
    Train Loss:  1.0234 (avg)
    Eval Loss:   1.1456
    Duration:    00:28:31
    Best so far: Yes (eval_loss: 1.1456)
```

### 6.6 Training Completion

```
  Training Complete
  =================

  Final Metrics:
    Train Loss:  0.8234
    Eval Loss:   0.9876
    Total Time:  01:24:15
    Total Steps: 10,968

  Outputs:
    Checkpoints: ./models/checkpoints/ (3 saved)
    Best model:  ./models/checkpoints/step-8000/ (eval_loss: 0.9812)

  Merging LoRA adapter into base model...
    Merged model: ./models/merged/

  Monitoring:
    TensorBoard: tensorboard --logdir ./runs/
    MLflow:      mlflow ui --port 5000

  Next steps:
    forge convert gguf --model ./models/merged
    forge chat --model ./models/merged  (HuggingFace inference)
```

### 6.7 Recommendations

1. **Ctrl+C handling**: Graceful shutdown. Save current checkpoint, print summary of what was completed, exit cleanly. Show: "Training interrupted. Checkpoint saved at step 2,450. Resume with: forge train llm --config forge.yaml --resume ./models/checkpoints/step-2450/"
2. **Dry run mode**: `forge train llm --dry-run` should validate everything, estimate resources, show what would happen, and exit without training. This is invaluable for testing configs.
3. **Auto-resume**: If a training run was interrupted and the user runs the same command, detect the existing checkpoint directory and ask: "Previous training run detected at step 2,450. Resume? [Y/n]"
4. **Loss spike alerts**: If loss suddenly increases by > 50%, show a yellow warning: "Loss spike detected (1.28 -> 3.45). This may indicate a learning rate issue."

---

## 7. llama.cpp Integration UX

### 7.1 forge convert gguf

```
$ forge convert gguf --model ./models/merged

  Converting HF model to GGUF format

  Source:  ./models/merged/ (16.1 GB, bf16)
  Output:  ./models/gguf/model-f16.gguf
  Type:    f16

  Loading model metadata... done
  Detected architecture: LlamaForCausalLM
  Vocab type: auto-detected (BPE, 128256 tokens)

  Converting tensors:
  [================================    ] 87%  Layer 28/32  (12.4 GB written)

  Conversion complete!

    Output:  ./models/gguf/model-f16.gguf (13.5 GB)
    Format:  GGUF v3, f16
    Layers:  32
    Vocab:   128,256 tokens

  Next steps:
    forge convert quantize --input ./models/gguf/model-f16.gguf --quant q4_k_m
    forge chat --model ./models/gguf/model-f16.gguf
```

### 7.2 forge convert quantize

Single-quant mode:

```
$ forge convert quantize \
    --input ./models/gguf/model-f16.gguf \
    --quant q4_k_m

  Quantizing: model-f16.gguf -> model-q4_k_m.gguf

  Method:  q4_k_m (4.5 bits/weight)
  Input:   13.5 GB (f16)
  Est:     ~4.1 GB output

  [============================        ] 78%  142 MB/s  ETA: 0:00:31

  Quantization complete!

    Output:   ./models/gguf/model-q4_k_m.gguf (4.07 GB)
    Ratio:    3.32x compression (13.5 GB -> 4.07 GB)
    Quality:  Good (recommended for most use cases)

  Next steps:
    forge chat --model ./models/gguf/model-q4_k_m.gguf
    forge serve ollama --model ./models/gguf/model-q4_k_m.gguf --name my-model
```

### 7.3 forge convert imatrix

```
$ forge convert imatrix \
    --model ./models/gguf/model-f16.gguf \
    --dataset auto

  Generating importance matrix for optimal quantization

  Model:    model-f16.gguf (13.5 GB)
  Dataset:  Built-in calibration data (wiki subset)
  Chunks:   512

  Processing calibration data:
  [====================                ] 56%  Chunk 287/512  ETA: 0:02:14

  Importance matrix saved!

    Output:  ./models/gguf/imatrix.dat (24.3 MB)

  Use with quantization:
    forge convert quantize --input model-f16.gguf --quant iq4_xs --imatrix imatrix.dat
    forge convert quantize --input model-f16.gguf --quant q4_k_m --imatrix imatrix.dat
```

### 7.4 Auto-Install Consent UX

The first time any llama.cpp operation is invoked, the auto-install flow must be transparent and consent-based:

```
  llama.cpp is required but not installed.

  ForgeML can install it automatically:
    - Clone from: github.com/ggerganov/llama.cpp
    - Build with: CUDA backend (detected NVIDIA GPU)
    - Location:   ~/.forgeml/llama.cpp/
    - Disk space: ~500 MB (source + build)

  This requires: cmake, gcc (detected: OK)

  Install llama.cpp now? [Y/n]
```

**Critical**: Never silently clone and build. Always ask. After the first install, subsequent operations proceed without prompting.

### 7.5 Build Failure Recovery UX

```
  Building llama.cpp with CUDA backend...

  ERROR: Build failed.

  cmake output (last 20 lines):
  -------------------------------------------------------
  -- CUDA Toolkit not found
  -- GGML_CUDA is ON but CUDA was not found
  CMake Error at CMakeLists.txt:42
  -------------------------------------------------------

  Full log: ~/.forgeml/llama.cpp/build.log

  Possible fixes:
    1. Install CUDA Toolkit: https://developer.nvidia.com/cuda-downloads
    2. Build without GPU:  forge convert gguf --llamacpp-backend cpu
    3. Set CUDA path:      export CUDA_HOME=/usr/local/cuda-12.4
    4. Use manual install: forge config set llamacpp.path /path/to/llama.cpp

  Need help? https://forgeml.dev/troubleshoot/llamacpp-build
```

### 7.6 Recommendations

1. **Cache the build.** Once built, do not rebuild unless the user runs `forge convert --rebuild-llamacpp` or llama.cpp is updated. Store a version marker file.
2. **Update check.** On first use each day (or with `forge convert --check-updates`), check if llama.cpp has new releases. Show: "llama.cpp update available (b4567 -> b4589). Update with: forge convert --update-llamacpp"
3. **--dataset auto for imatrix** should use a bundled small calibration dataset (Wikipedia subset or similar). Do not require the user to provide one. Make it zero-config.
4. **Naming convention for batch quant outputs**: The `--naming` flag default should be `{model}-{quant}.gguf` where `{model}` is derived from the input filename sans extension. Example: `model-f16.gguf` -> `model-q4_k_m.gguf`.
5. **Show quality guidance in quant output.** After each quantization, show a one-line quality description: "Quality: Good (recommended for most use cases)" for q4_k_m, "Quality: Near-lossless" for q8_0, "Quality: Reduced -- use only if memory-constrained" for q3_k_s.

---

## 8. forge serve and forge chat Experience

### 8.1 forge serve llamacpp

```
$ forge serve llamacpp --model ./models/gguf/model-q4_k_m.gguf

  Starting llama.cpp server

  Model:      model-q4_k_m.gguf (4.07 GB, q4_k_m)
  Host:       127.0.0.1:8080
  Context:    4096 tokens
  GPU layers: 33/33 (fully offloaded)
  Threads:    8

  Loading model... done (2.3s)

  Server running at http://127.0.0.1:8080

  Endpoints:
    POST /v1/chat/completions    OpenAI-compatible chat
    POST /v1/completions         Text completion
    POST /v1/embeddings          Embeddings (if enabled)
    GET  /health                 Health check

  Test with:
    curl http://127.0.0.1:8080/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d '{"messages":[{"role":"user","content":"Hello!"}]}'

  Press Ctrl+C to stop the server.
```

### 8.2 forge serve ollama

```
$ forge serve ollama \
    --model ./models/gguf/model-q4_k_m.gguf \
    --name my-chatbot

  Creating Ollama model: my-chatbot

  GGUF:      model-q4_k_m.gguf (4.07 GB)
  Template:  auto-detected (llama3)
  System:    (from forge.yaml)

  Generated Modelfile:
  -------------------------------------------------------
  FROM ./models/gguf/model-q4_k_m.gguf
  TEMPLATE """..."""
  SYSTEM """You are a helpful assistant."""
  PARAMETER temperature 0.7
  PARAMETER top_p 0.9
  PARAMETER stop <|eot_id|>
  -------------------------------------------------------

  Registering with Ollama... done

  Model registered: my-chatbot:latest

  Usage:
    ollama run my-chatbot
    forge chat --ollama my-chatbot
```

### 8.3 forge chat

Interactive chat should feel responsive and native:

```
$ forge chat --model ./models/gguf/model-q4_k_m.gguf

  ForgeML Chat
  Model: model-q4_k_m.gguf (4.07 GB, q4_k_m)
  Context: 4096 tokens | GPU layers: 33 | Threads: 8

  Type /help for commands, /quit to exit.

  You: What is machine learning?

  Assistant: Machine learning is a subset of artificial intelligence that
  focuses on developing algorithms and statistical models that enable
  computer systems to improve their performance on a specific task
  through experience, without being explicitly programmed...

  [128 tokens, 42.3 tok/s, 3.1s]

  You: /stats

  Session Statistics:
    Messages:     2
    Tokens used:  267 / 4096 (6.5%)
    Avg speed:    41.8 tok/s
    Session time: 00:01:23

  You: /quit
```

Chat meta-commands:

| Command | Action |
|---|---|
| `/help` | Show available commands |
| `/quit` or `/exit` | Exit chat |
| `/stats` | Show session statistics |
| `/clear` | Clear conversation history |
| `/system <text>` | Set/change system prompt |
| `/save <path>` | Save conversation to file |
| `/temp <float>` | Change temperature |
| `/ctx` | Show remaining context |

### 8.4 Recommendations

1. **Token speed display after each response.** Users always want to know inference speed. Show it in a subtle gray line after each assistant message: `[128 tokens, 42.3 tok/s, 3.1s]`.
2. **Streaming output.** Assistant responses must stream token-by-token, not appear as a block. This is fundamental to chat UX.
3. **Multiline input.** Support `"""` or `\` at end of line for multiline user messages.
4. **Ctrl+C during generation** should stop generation (not exit chat). A second Ctrl+C exits chat.
5. **Serve command should validate Ollama is running** before attempting registration. If Ollama is not installed or not running, show: "Ollama not detected. Install from: https://ollama.ai. Start with: ollama serve"

---

## 9. Configuration UX

### 9.1 Config Discovery and Validation

```
$ forge train llm --config forge.yaml --dry-run

  Validating forge.yaml...

    task.type:           text/chat      OK
    model.base:          Llama-3.1-8B   OK  (found on HuggingFace Hub)
    dataset.source:      alpaca         OK  (52,002 samples)
    training.backend:    auto -> unsloth
    training.lora.rank:  32             OK
    training.epochs:     3              OK
    training.batch_size: 4              OK  (est. VRAM: 16.6 GB)

  All checks passed. Ready to train.
```

### 9.2 Config Errors

Errors must be specific with line numbers:

```
$ forge train llm --config forge.yaml

  Configuration error in forge.yaml:

    Line 14:  training.batch_size: 64
              ^^^^^^^^^^^^^^^^^^^^^^^^
              Estimated VRAM: 48.2 GB, but only 24.0 GB available.
              Suggestion: Reduce to batch_size: 4 (or increase
              gradient_accumulation_steps to maintain effective batch size)

    Line 22:  training.lr_scheduler: "linerar"
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
              Unknown scheduler "linerar". Did you mean "linear"?
              Valid options: linear, cosine, cosine_with_restarts,
                           polynomial, constant, constant_with_warmup
```

### 9.3 CLI Overrides

Every config value should be overridable from the CLI. The override syntax should use dot-notation:

```bash
forge train llm --config forge.yaml \
  --set training.batch_size=2 \
  --set training.epochs=5 \
  --set training.learning_rate=1e-4
```

Alternatively, common overrides get dedicated flags (as shown in the help text): `--batch-size`, `--epochs`, `--lr`. These are syntactic sugar for `--set`.

### 9.4 Config Schemas and Auto-Complete

Generate JSON Schema from the config dataclasses and ship it with the package. This enables:
- YAML validation in VS Code with the YAML extension
- Auto-completion in editors
- `forge config validate forge.yaml` as a standalone command

Include a schema reference comment at the top of generated configs:

```yaml
# yaml-language-server: $schema=https://forgeml.dev/schema/v1/forge.json
```

### 9.5 Recommendations

1. **`forge config show`** -- Show the fully resolved config (with defaults filled in, CLI overrides applied, auto-detection results). This is the "what will actually run" view.
2. **`forge config diff old.yaml new.yaml`** -- Compare two configs, highlighting differences. Useful when iterating on hyperparameters.
3. **Environment variable overrides.** Support `FORGE_TRAINING_BATCH_SIZE=2` style overrides for CI/CD. Priority: CLI flags > env vars > config file > defaults.
4. **Config file auto-detection.** If `--config` is not specified, look for `forge.yaml`, then `forge.yml`, then `configs/default.yaml` in the current directory. Show which file was auto-detected: "Using config: ./forge.yaml (auto-detected)"
5. **Unknown key warnings.** If the YAML contains a key not in the schema, warn (do not error): "Warning: Unknown key 'training.schedular' in forge.yaml:14. Ignored. Did you mean 'training.lr_scheduler'?"

---

## 10. Rich Console Output Standards

### 10.1 Color Palette

Define a consistent color system used across all commands:

| Semantic Role | Color | Rich Style | Usage |
|---|---|---|---|
| Success | Green | `[green]` | Completion messages, checkmarks |
| Warning | Yellow | `[yellow]` | Non-fatal issues, suggestions |
| Error | Red | `[red]` | Failures, critical issues |
| Info / Label | Cyan | `[cyan]` | Key names, command names |
| Value / Data | White (default) | `[default]` | Values, paths, numbers |
| Muted / Secondary | Dim gray | `[dim]` | Timestamps, metadata, hints |
| Emphasis | Bold | `[bold]` | Headers, important values |
| Path / Code | Magenta | `[magenta]` | File paths, code snippets |

### 10.2 Component Library

Define reusable Rich output components:

**Section header:**
```python
console.print()
console.print("[bold cyan]Training Complete[/bold cyan]")
console.print("[dim]" + "=" * 40 + "[/dim]")
```
Renders:
```
  Training Complete
  ========================================
```

**Key-value pair:**
```python
console.print(f"  [cyan]Model:[/cyan]  meta-llama/Llama-3.1-8B-Instruct")
```
Renders:
```
  Model:  meta-llama/Llama-3.1-8B-Instruct
```

**Status indicator:**
```python
# Success
console.print("  [green]\u2713[/green] Configuration valid")
# Failure
console.print("  [red]\u2717[/red] CUDA not available")
# Warning
console.print("  [yellow]![/yellow] Low disk space (< 10 GB free)")
# Info
console.print("  [cyan]\u2022[/cyan] Using auto-detected backend: unsloth")
```

**Progress bars** (Rich Progress):
```python
with Progress(
    SpinnerColumn(),
    TextColumn("[progress.description]{task.description}"),
    BarColumn(bar_width=40),
    TaskProgressColumn(),
    TimeRemainingColumn(),
    TransferSpeedColumn(),  # For download/conversion tasks
) as progress:
    task = progress.add_task("Quantizing q4_k_m...", total=total_size)
```

**Tables** (Rich Table):
```python
table = Table(title="Quantization Results", show_header=True)
table.add_column("File", style="magenta")
table.add_column("Quant", style="cyan")
table.add_column("Size", justify="right")
table.add_column("Quality", style="green")
```

**Panels** for important summaries:
```python
panel = Panel(
    summary_text,
    title="[bold]Training Summary[/bold]",
    border_style="green",
    padding=(1, 2),
)
console.print(panel)
```

### 10.3 "Next Steps" Pattern

Every command that produces output the user will act on should end with a "Next steps" block:

```python
console.print()
console.print("[dim]Next steps:[/dim]")
console.print(f"  [cyan]forge convert gguf[/cyan] --model ./models/merged")
console.print(f"  [cyan]forge chat[/cyan] --model ./models/merged")
```

This pattern is used by `gh`, `npm`, and `cargo` -- users find it extremely helpful.

### 10.4 Verbosity Levels

| Level | Flag | What is shown |
|---|---|---|
| Quiet | `--quiet` / `-q` | Errors only, no progress, final output path only |
| Normal | (default) | Progress bars, summaries, next steps |
| Verbose | `--verbose` / `-v` | + backend logs, config resolution, system checks |
| Debug | `--debug` | + full stack traces, subprocess output, timing |

### 10.5 Machine-Readable Output

For scripting, support `--json` on every command that produces structured output:

```bash
forge hardware --json
forge train llm --config forge.yaml --json  # Outputs metrics as JSON on completion
forge convert quantize --json               # Outputs file paths and sizes as JSON
```

The `--json` flag suppresses all Rich formatting and outputs a single JSON object to stdout. Progress and status messages go to stderr.

---

## 11. Error Handling UX

### 11.1 Error Taxonomy

ForgeML must handle errors in 5 categories, each with a distinct output pattern:

#### Category 1: Configuration Errors (preventable, fixable before training)

```
  ERROR: Invalid configuration

  forge.yaml, line 14:
    training.batch_size: 64
    ^^^^^^^^^^^^^^^^^^^^^^^^

  The batch size of 64 would require ~48 GB VRAM, but your
  GPU (RTX 4090) has only 24 GB.

  Fix: Reduce batch_size to 4 and increase gradient_accumulation_steps
  to 64 for the same effective batch size.

    training:
      batch_size: 4
      gradient_accumulation_steps: 64
```

#### Category 2: Dependency Errors (missing software, wrong versions)

```
  ERROR: Missing dependency

  PyTorch with CUDA support is required for GPU training.

  Detected: torch 2.3.0+cpu (CPU only)
  Required: torch >= 2.0 with CUDA

  Fix:
    pip install torch --index-url https://download.pytorch.org/whl/cu124

  Or install with ForgeML's torch extras:
    pip install forgeml[torch]
```

#### Category 3: Runtime Errors (CUDA OOM, model not found, network failures)

**CUDA Out of Memory:**
```
  ERROR: CUDA out of memory

  GPU ran out of memory at training step 1,247.
  Allocated: 23.8 GB / 24.0 GB

  Last checkpoint saved: ./models/checkpoints/step-1000/

  Fixes (try in order):
    1. Reduce batch_size:  --set training.batch_size=2
    2. Reduce seq_length:  --set training.max_seq_length=2048
    3. Enable gradient checkpointing: --set training.gradient_checkpointing=true
    4. Use 4-bit quantization: --set training.quantization=4bit

  Resume after fixing:
    forge train llm --config forge.yaml --resume ./models/checkpoints/step-1000/
```

**Model not found on HuggingFace:**
```
  ERROR: Model not found

  Could not find "meta-lama/Llama-3.1-8B-Instruct" on HuggingFace Hub.

  Did you mean:
    - meta-llama/Llama-3.1-8B-Instruct
    - meta-llama/Llama-3.2-8B-Instruct

  Check: https://huggingface.co/meta-llama

  If this is a gated model, log in first:
    huggingface-cli login
```

**Network failure during download:**
```
  ERROR: Download failed

  Connection to huggingface.co timed out while downloading
  meta-llama/Llama-3.1-8B-Instruct (shard 3/4, 2.1 GB / 5.4 GB)

  Downloaded shards are cached. Re-run the same command to resume:
    forge train llm --config forge.yaml

  If behind a proxy:
    export HTTPS_PROXY=http://proxy:port
```

#### Category 4: llama.cpp Build/Runtime Errors

```
  ERROR: llama.cpp quantization failed

  llama-quantize exited with code 1.

  Output:
    error: failed to open input file './models/gguf/model-f16.gguf'

  The input GGUF file does not exist or is not readable.
  Expected: ./models/gguf/model-f16.gguf

  Did you run the conversion step first?
    forge convert gguf --model ./models/merged
```

#### Category 5: Warnings (non-fatal, informational)

```
  WARNING: Slow training detected

  Training speed (245 tokens/sec) is significantly below expected
  (~3,800 tokens/sec) for your hardware.

  Possible causes:
    - Data loading bottleneck (try --set training.dataloader_workers=4)
    - Small batch size causing GPU underutilization
    - Disk I/O slow (consider moving data to SSD)
```

### 11.2 Exit Codes

| Code | Meaning | Usage |
|---|---|---|
| 0 | Success | Command completed successfully |
| 1 | General error | Unspecified failure |
| 2 | Configuration error | Invalid config, missing required options |
| 3 | Dependency error | Missing/wrong version of required software |
| 4 | Runtime error | Training failure, OOM, model load failure |
| 5 | Network error | Download failure, Hub connection issues |
| 6 | Build error | llama.cpp compilation failure |
| 10 | Interrupted | Ctrl+C / graceful shutdown (checkpoint saved) |

### 11.3 Recommendations

1. **Never show raw Python tracebacks to users** in normal mode. Catch all exceptions at the CLI boundary and translate them to user-friendly messages. Show tracebacks only with `--debug`.
2. **Fuzzy-match suggestions.** When a user typos a model name, quant type, task type, or config key, use Levenshtein distance to suggest corrections.
3. **Link to documentation.** Every error category should include a URL to the relevant troubleshooting page.
4. **Log file for all runs.** Write detailed logs to `./forge.log` (or `~/.forgeml/logs/`) so users can share logs when asking for help. Show the log path in error messages.
5. **Pre-flight checks.** Before any long operation, run validation: check disk space, GPU availability, model existence, dataset accessibility. Fail fast with a clear message.

---

## 12. Flag and Option Conventions

### 12.1 Naming Rules

| Rule | Convention | Example |
|---|---|---|
| Short flag for common options | Single letter, lowercase | `-c` for `--config`, `-m` for `--model` |
| Long flag style | Kebab-case (hyphens) | `--batch-size`, `--output-dir` |
| Boolean flags | `--flag` to enable, `--no-flag` to disable | `--flash-attention` / `--no-flash-attention` |
| Enum-like options | Lowercase, underscore for compound | `--quant q4_k_m`, `--task text/chat` |
| Path options | Always accept both relative and absolute | `--model ./models/merged` |
| Multiple values | Comma-separated string | `--quant q4_k_m,q5_k_m,q8_0` |

### 12.2 Short Flag Allocation (Phase 1)

Reserve short flags carefully -- they are a scarce resource.

| Short | Long | Scope | Rationale |
|---|---|---|---|
| `-c` | `--config` | Global | Most common flag across all commands |
| `-m` | `--model` | train, convert, serve, chat | The primary input for most commands |
| `-d` | `--dataset` | train | Datasets are secondary to models |
| `-o` | `--output` / `--output-dir` | convert | Standard Unix convention |
| `-t` | `--task` | train | Task type selector |
| `-b` | `--backend` | train | Backend selector |
| `-q` | `--quant` | convert quantize | Quantization type |
| `-n` | `--name` | serve ollama | Model name for registration |
| `-y` | `--yes` | Global | Skip confirmation prompts |
| `-v` | `--verbose` | Global | Verbose output |

### 12.3 Conflict Avoidance

Note that `-m` is used for `--model` globally but was used for `--metrics` in the current `eval` command skeleton. **Resolve this by making `--model` always `-m`** (it is the more frequent flag) and giving `--metrics` no short form, or using `--metric` (singular).

### 12.4 Flag Consistency Across Commands

The same concept must always use the same flag name:

| Concept | Flag | Never use |
|---|---|---|
| Input model | `--model` / `-m` | `--checkpoint`, `--input-model`, `--base` |
| Config file | `--config` / `-c` | `--cfg`, `--conf`, `--yaml` |
| Output path | `--output` / `-o` | `--out`, `--target`, `--dest` |
| Output directory | `--output-dir` | `--outdir`, `--out-dir` |
| Quantization type | `--quant` / `-q` | `--quantize`, `--quant-type`, `--method` |
| GPU layers | `--gpu-layers` | `--ngl`, `--n-gpu-layers` |
| Context size | `--ctx-size` | `--context`, `--ctx`, `--context-size` |
| Number of threads | `--threads` | `-j`, `--num-threads` |

---

## 13. Accessibility Considerations

### 13.1 Color-Blind Friendly Output

The default color palette (Section 10.1) avoids red-green adjacency in information-critical contexts. Additional measures:

1. **Never use color alone to convey status.** Always pair with a symbol:
   - Success: `[green]checkmark[/green]` (the checkmark character, not just green text)
   - Error: `[red]X[/red]` (the X character)
   - Warning: `[yellow]![/yellow]` (exclamation mark)

2. **Progress bars use fill characters, not color gradients.** The standard `[=====>    ]` pattern is readable in monochrome.

3. **`--no-color` flag** disables all ANSI color codes. Rich respects `NO_COLOR` environment variable per https://no-color.org/.

4. **Test with `NO_COLOR=1`** to verify all output is meaningful without color.

### 13.2 Screen Reader Compatibility

1. **Avoid excessive use of Rich's Live display** for critical information. Live displays (in-place updates) are invisible to screen readers. Log key events (epoch completion, errors, final summary) as regular print output that enters the terminal scrollback.

2. **Provide `--log-format plain`** that outputs one event per line with no ANSI codes, no progress bars, no spinners. This mode is screen-reader friendly and also useful for CI/CD log capture.

   ```
   [2026-02-25 14:32:01] INFO  Training started: text/chat SFT
   [2026-02-25 14:32:01] INFO  Model: meta-llama/Llama-3.1-8B-Instruct
   [2026-02-25 14:32:01] INFO  Backend: unsloth
   [2026-02-25 14:35:00] INFO  Step 100/3656  loss=2.1234  lr=1.2e-4
   [2026-02-25 14:38:00] INFO  Step 200/3656  loss=1.8765  lr=1.5e-4
   ...
   [2026-02-25 15:56:01] INFO  Training complete. Final loss: 0.8234
   ```

3. **Structured output with `--json`** enables programmatic consumption by assistive technology tools.

### 13.3 Terminal Width Handling

1. **Auto-detect terminal width** (Rich does this). Never hard-code 80 or 120 columns.
2. **Graceful degradation at narrow widths** (< 60 cols). Tables should wrap or switch to key-value layout. Progress bars should shorten.
3. **Test at 80 columns** as the primary design target. Many terminals, SSH sessions, and VS Code panels default to 80 columns.

### 13.4 Internationalization Notes (Future)

While Phase 1 is English-only, design the output system with i18n in mind:
1. All user-facing strings should be defined in one module (not scattered across code).
2. Avoid concatenating translated strings with formatting -- use format strings with named placeholders.
3. Numbers should use the user's locale for formatting where possible (via Python's `locale` module).

---

## 14. Suggested Component and Interaction Tests

### 14.1 CLI Smoke Tests

```python
# test_cli_smoke.py
"""Verify all Phase 1 commands are registered and show help."""

import pytest
from typer.testing import CliRunner
from forgeml.cli import app

runner = CliRunner()

@pytest.mark.parametrize("command,subcommand", [
    (["--help"], None),
    (["--version"], None),
    (["init", "--help"], None),
    (["train", "--help"], None),
    (["train", "llm", "--help"], None),
    (["convert", "--help"], None),
    (["convert", "gguf", "--help"], None),
    (["convert", "quantize", "--help"], None),
    (["convert", "imatrix", "--help"], None),
    (["serve", "--help"], None),
    (["serve", "llamacpp", "--help"], None),
    (["serve", "ollama", "--help"], None),
    (["chat", "--help"], None),
    (["hardware", "--help"], None),
])
def test_command_help(command, subcommand):
    result = runner.invoke(app, command)
    assert result.exit_code == 0
    assert "Usage" in result.output or "usage" in result.output


def test_version_output():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "forge" in result.output.lower()
```

### 14.2 Config Validation Tests

```python
# test_config_validation.py
"""Verify config parsing, validation, and error messages."""

def test_valid_config_parses():
    """A well-formed forge.yaml should parse without errors."""

def test_missing_required_field_shows_error():
    """Missing task.type should produce a clear error with line number."""

def test_unknown_key_shows_warning():
    """Unknown keys should warn, not error."""

def test_typo_suggestion():
    """'linerar' scheduler should suggest 'linear'."""

def test_cli_override_applies():
    """--set training.batch_size=2 should override config file value."""

def test_env_var_override_applies():
    """FORGE_TRAINING_BATCH_SIZE=2 should override config file value."""

def test_config_auto_detection():
    """In a directory with forge.yaml, --config should be optional."""
```

### 14.3 Output Formatting Tests

```python
# test_output_formatting.py
"""Verify Rich output meets UX standards."""

def test_no_color_mode():
    """--no-color should produce output with no ANSI escape codes."""

def test_json_output_mode():
    """--json should produce valid JSON to stdout."""

def test_quiet_mode_minimal_output():
    """--quiet should show only errors and final result path."""

def test_error_includes_suggestion():
    """All error messages should include at least one actionable suggestion."""

def test_error_includes_exit_code():
    """Error category determines exit code per the exit code table."""

def test_next_steps_shown_on_success():
    """Successful commands should end with a 'Next steps' block."""

def test_progress_bar_renders():
    """Long operations should show a progress bar (captured in Rich console)."""

def test_narrow_terminal_no_crash():
    """Output at 40 columns should not crash or produce garbled text."""
```

### 14.4 Hardware Detection Tests

```python
# test_hardware.py
"""Verify hardware detection and recommendation logic."""

def test_nvidia_gpu_detected(mock_nvidia):
    """NVIDIA GPU should be detected with correct VRAM."""

def test_no_gpu_shows_cpu_message():
    """No GPU should show CPU-only message with recommendations."""

def test_recommendations_match_vram():
    """24 GB VRAM should recommend up to 13B models for text/chat."""

def test_vram_estimation_accuracy():
    """Estimated VRAM for known model+config combos should be within 20%."""

def test_json_output_structure():
    """--json output should have gpu, cpu, ram, recommendations keys."""
```

### 14.5 Error Handling Tests

```python
# test_error_handling.py
"""Verify user-friendly error messages for all error categories."""

def test_cuda_oom_message():
    """CUDA OOM should show fix suggestions and resume command."""

def test_model_not_found_suggests_similar():
    """Typo'd model name should suggest close matches."""

def test_missing_dependency_shows_install_command():
    """Missing torch should show pip install command."""

def test_config_error_shows_line_number():
    """Config errors should reference the YAML file and line."""

def test_network_error_shows_retry():
    """Network failure should suggest re-running the command."""

def test_build_error_shows_log_path():
    """llama.cpp build failure should show path to build.log."""

def test_no_traceback_in_normal_mode():
    """Python tracebacks should not appear without --debug."""

def test_traceback_in_debug_mode():
    """--debug should show full Python traceback."""
```

### 14.6 Interaction Tests (forge init wizard)

```python
# test_init_interactive.py
"""Verify the interactive project scaffolding wizard."""

def test_interactive_init_creates_project(tmp_path):
    """Interactive init with all prompts answered should create project structure."""

def test_non_interactive_init_with_flags(tmp_path):
    """--template text/chat --no-interactive should scaffold without prompts."""

def test_generated_yaml_is_valid(tmp_path):
    """The forge.yaml generated by init should pass config validation."""

def test_generated_yaml_has_comments():
    """Generated config should contain explanatory comments."""

def test_list_templates():
    """--list-templates should show all available templates."""

def test_init_in_existing_directory_warns():
    """Init in a non-empty directory should warn and ask to proceed."""

def test_gitignore_created(tmp_path):
    """Init should create a .gitignore with model and log patterns."""
```

### 14.7 llama.cpp Integration Tests

```python
# test_llamacpp_integration.py
"""Verify llama.cpp auto-install, conversion, and quantization flows."""

def test_llamacpp_not_installed_shows_prompt(mock_no_llamacpp):
    """Should prompt to install when llama.cpp is missing."""

def test_llamacpp_install_declined_shows_manual(mock_no_llamacpp):
    """Declining auto-install should show manual install instructions."""

def test_convert_gguf_produces_valid_file(mock_llamacpp, sample_model):
    """GGUF conversion should produce a file that passes basic validation."""

def test_quantize_produces_smaller_file(sample_gguf):
    """Quantized output should be smaller than input."""

def test_batch_quantize_produces_all_files(sample_gguf):
    """Batch quant with 3 types should produce 3 output files."""

def test_imatrix_generates_dat_file(sample_gguf):
    """Imatrix generation should produce a .dat file."""

def test_build_failure_shows_actionable_error(mock_build_fail):
    """Build failure should show log path and fix suggestions."""
```

---

## 15. Migration Notes: Click to Typer

The current codebase uses Click. The design doc specifies Typer + Rich. This migration has UX implications:

### 15.1 What Changes

| Aspect | Click (current) | Typer (target) |
|---|---|---|
| Entry point | `@click.group()` + `@main.command()` | `app = typer.Typer()` + `@app.command()` |
| Subcommands | `@main.group()` | Nested `typer.Typer()` instances |
| Script entry | `forgeml.cli:main` | `forgeml.cli:app` |
| Test runner | `click.testing.CliRunner` | `typer.testing.CliRunner` |
| Help format | Click's default | Typer's Rich-powered help (built-in) |
| Type hints | Decorators only | Type hints on function params |

### 15.2 UX Improvements from Migration

1. **Rich-powered help output** is automatic with Typer. Help text gets syntax highlighting, better formatting, and panel borders.
2. **Type hints become documentation.** `def train(model: str, epochs: int = 3)` auto-generates help text showing types and defaults.
3. **Enum types** become dropdown choices automatically. `class Task(str, Enum): chat = "chat"` shows valid options in help.
4. **Error messages** from Typer are more structured than Click's defaults.

### 15.3 Backward Compatibility

Register both entry points during migration:

```toml
[project.scripts]
forge = "forgeml.cli:app"
forgeml = "forgeml.cli:app"
```

The old `forgeml` command should still work but can print a deprecation notice in a later phase.

---

## 16. Summary of Recommendations

### Critical (must-have for Phase 1)

| # | Recommendation | Section |
|---|---|---|
| C1 | Register `forge` as primary CLI entry point (not `forgeml`) | 2.2 |
| C2 | Migrate from Click to Typer before building new commands | 15 |
| C3 | Implement the "Next steps" pattern on every command output | 10.3 |
| C4 | Pre-training validation summary with VRAM estimate and confirmation prompt | 6.1 |
| C5 | Graceful Ctrl+C handling with checkpoint save and resume instructions | 6.7 |
| C6 | Never show raw Python tracebacks in normal mode | 11.3 |
| C7 | All errors must include actionable fix suggestions | 11 |
| C8 | Support `--no-color` and respect `NO_COLOR` env var | 13.1 |
| C9 | `--json` output mode for scripting on all commands | 10.5 |
| C10 | Interactive `forge init` wizard with non-interactive flag fallback | 4 |
| C11 | llama.cpp auto-install must be consent-based (prompt before clone+build) | 7.4 |
| C12 | Streaming token output in `forge chat` | 8.4 |

### Important (high impact, should target for Phase 1)

| # | Recommendation | Section |
|---|---|---|
| I1 | Rich Live display for training progress (in-place updates, not scrolling) | 6.3 |
| I2 | Loss trend mini-line in training display | 6.3 |
| I3 | Hardware VRAM budget visualization | 5.3 |
| I4 | Config auto-detection (find forge.yaml in current directory) | 9.5 |
| I5 | Fuzzy-match suggestions for typos in model names, quant types, config keys | 11.3 |
| I6 | Dry-run mode for training (`--dry-run`) | 6.7 |
| I7 | Batch quantization plan display with estimated sizes | 3.4 |
| I8 | Token speed display after each chat response | 8.4 |
| I9 | `--log-format plain` for screen readers and CI/CD | 13.2 |
| I10 | Generated YAML configs with inline comments | 4.4 |

### Nice-to-Have (target later in Phase 1 or Phase 2)

| # | Recommendation | Section |
|---|---|---|
| N1 | `forge config show` to display fully resolved config | 9.5 |
| N2 | `forge config diff` to compare two configs | 9.5 |
| N3 | Auto-resume detection for interrupted training | 6.7 |
| N4 | Loss spike warning during training | 6.7 |
| N5 | llama.cpp update check (daily, non-blocking) | 7.6 |
| N6 | JSON Schema generation for editor auto-complete | 9.4 |
| N7 | Environment variable config overrides (`FORGE_*`) | 9.5 |
| N8 | Chat meta-commands (`/stats`, `/save`, `/system`) | 8.3 |

---

## Appendix A: Quick Reference -- Command Cheat Sheet

For inclusion in `forge --help` or as a printable reference:

```
QUICK REFERENCE: ForgeML Phase 1 Commands
==========================================

Setup:
  forge init <name> --template text/chat     Create new project
  forge hardware                              Show GPU/CPU and recommendations
  forge hardware --task text/chat --model X   Task-specific VRAM estimate

Train:
  forge train llm -c forge.yaml              Train from config file
  forge train llm -m <model> -d <data>       Train with inline args
  forge train llm -c forge.yaml --dry-run    Validate without training

Convert (GGUF):
  forge convert gguf -m ./models/merged      HF model -> GGUF (f16)
  forge convert quantize -i f16.gguf -q q4_k_m   Quantize GGUF
  forge convert quantize -i f16.gguf -q q4_k_m,q5_k_m,q8_0  Batch quantize
  forge convert imatrix -m f16.gguf          Generate importance matrix

Serve:
  forge serve llamacpp -m model.gguf         Start OpenAI-compat server
  forge serve ollama -m model.gguf -n name   Register with Ollama

Chat:
  forge chat -m model.gguf                   Interactive GGUF chat

Global flags:
  --verbose / -v         Debug output
  --quiet / -q           Minimal output
  --json                 Machine-readable JSON output
  --no-color             Disable colors
  --yes / -y             Skip confirmation prompts
  --help                 Show help for any command
```

## Appendix B: Consistent Naming Map

Cross-referencing flag names across all Phase 1 commands to ensure consistency:

```
Flag              init  train  convert  serve  chat  hardware
                        llm    gguf/q   lcp/ol
--config / -c      .     X      .        .      .      .
--model / -m       X     X      X        X      X      .
--dataset / -d     .     X      .        .      .      .
--task / -t        X     X      .        .      .      X
--output / -o      .     .      X        .      .      .
--output-dir       .     X      X        .      .      .
--backend / -b     .     X      .        .      .      .
--quant / -q       .     .      X        .      .      .
--name / -n        X     .      .        X      .      .
--yes / -y         X     X      X        X      .      .
--json             .     X      X        X      .      X
--verbose / -v     .     X      X        X      X      X
--no-color         X     X      X        X      X      X
--template         X     .      .        .      .      .
--ctx-size         .     .      .        X      X      .
--gpu-layers       .     .      .        X      X      .
--threads          .     .      X        X      X      .
--host             .     .      .        X      .      .
--port             .     .      .        X      .      .
--dry-run          .     X      .        .      .      .
--resume           .     X      .        .      .      .
--imatrix          .     .      X        .      .      .

X = supported, . = not applicable
```

## Appendix C: Exit Code Reference

```
Code  Name              When
----  ----------------  ----------------------------------------
0     SUCCESS           Command completed successfully
1     GENERAL_ERROR     Unspecified/unknown failure
2     CONFIG_ERROR      Invalid config file, missing required options
3     DEPENDENCY_ERROR  Missing software, wrong version
4     RUNTIME_ERROR     Training OOM, model load failure, process crash
5     NETWORK_ERROR     Download timeout, Hub unreachable
6     BUILD_ERROR       llama.cpp build failure, cmake error
10    INTERRUPTED       User pressed Ctrl+C, checkpoint was saved
```
