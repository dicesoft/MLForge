# ForgeML — Universal CLI ML & LLM Training Toolkit

## End-to-End Architecture & Design Document — v2.0

---

## 1. Executive Summary

**ForgeML** is a unified, open-source CLI tool that streamlines the full lifecycle of machine learning across **every modality**: text (chat, instruction, completion, code), vision (classification, detection, segmentation, generation), audio (speech recognition, TTS, music), multimodal (vision-language, audio-language), and classical ML (tabular, time-series, recommendation). It orchestrates best-in-class open-source libraries behind a consistent CLI, from data preparation through training, evaluation, conversion (with first-class llama.cpp / GGUF support), serving, and publishing.

**Design principles:**

- **Universal task coverage** — text, vision, audio, multimodal, classical ML, and reinforcement learning
- **Library-agnostic orchestration** — swappable backends per modality (Unsloth, TRL, Axolotl, torchtune, Whisper, YOLO, etc.)
- **Standards-first** — HuggingFace-compatible formats, SafeTensors, GGUF, ONNX, CoreML, TFLite
- **llama.cpp native** — first-class GGUF quantization, conversion, benchmarking, and serving
- **Publish anywhere** — HuggingFace Hub, Ollama, local serving (vLLM, llama.cpp server, Ollama)
- **Observable by default** — MLflow, TensorBoard, W&B (free tier) from day one
- **Cross-platform** — Linux, macOS, WSL2; NVIDIA, AMD ROCm, Apple Silicon (MPS), CPU, and edge

---

## 2. Universal Task Type System

ForgeML organizes all ML work around a **task type taxonomy**. Every command (`train`, `eval`, `convert`, `serve`) dispatches to the correct backend based on the declared task.

### 2.1 Complete Task Type Taxonomy

```
forge.tasks
├── text/
│   ├── chat                    # Multi-turn conversational (ChatML, ShareGPT)
│   ├── instruction             # Single-turn instruction-following (Alpaca, OpenOrca)
│   ├── completion              # Causal language modeling / continued pretraining
│   ├── code                    # Code generation and completion
│   ├── dpo                     # Direct Preference Optimization (chosen/rejected pairs)
│   ├── rlhf                    # Reinforcement Learning from Human Feedback
│   ├── kto                     # Kahneman-Tversky Optimization
│   ├── orpo                    # Odds Ratio Preference Optimization
│   ├── classification          # Text classification / sentiment
│   ├── ner                     # Named entity recognition
│   ├── summarization           # Text summarization
│   ├── translation             # Machine translation
│   ├── qa                      # Question answering (extractive, generative)
│   ├── embedding               # Sentence / document embeddings
│   └── retrieval               # RAG / retrieval model training
│
├── vision/
│   ├── classification          # Image classification (ViT, ResNet, EfficientNet)
│   ├── object_detection        # Object detection (YOLO, DETR, Faster R-CNN)
│   ├── segmentation            # Semantic / instance segmentation (SAM, Mask R-CNN)
│   ├── generation              # Image generation (Stable Diffusion finetuning, LoRA)
│   ├── ocr                     # Optical character recognition
│   └── depth_estimation        # Monocular depth estimation
│
├── audio/
│   ├── asr                     # Automatic speech recognition (Whisper finetuning)
│   ├── tts                     # Text-to-speech (Bark, VITS, Coqui)
│   ├── classification          # Audio event classification
│   ├── speaker_id              # Speaker identification / verification
│   └── music_generation        # Music generation (AudioCraft, MusicGen)
│
├── multimodal/
│   ├── vlm                     # Vision-language models (LLaVA, InternVL, Qwen-VL)
│   ├── alm                     # Audio-language models (Whisper + LLM)
│   ├── image_text_matching     # CLIP-style contrastive training
│   ├── video_understanding     # Video QA, captioning
│   └── document_understanding  # Document AI (LayoutLM, Donut)
│
├── tabular/
│   ├── classification          # Tabular classification (sklearn, XGBoost, etc.)
│   ├── regression              # Tabular regression
│   ├── clustering              # Unsupervised clustering
│   ├── anomaly_detection       # Anomaly / outlier detection
│   ├── time_series             # Time-series forecasting
│   └── recommendation          # Collaborative / content-based filtering
│
└── other/
    ├── rl                      # Reinforcement learning
    ├── graph                   # Graph neural networks
    └── diffusion               # Diffusion model training (any modality)
```

### 2.2 Task Configuration Schema

Every task type maps to a **task config block** in the YAML config:

```yaml
task:
  type: "text/chat"              # From taxonomy above
  
  # Format tells ForgeML how to parse the dataset
  format: "chatml"               # Per-task format options (see Section 2.3)
  
  # Template defines how to structure inputs
  template:
    system: "You are a helpful assistant."
    columns:
      instruction: "question"
      input: "context"            # Optional
      output: "answer"
      chosen: "preferred"         # For DPO/KTO
      rejected: "dispreferred"    # For DPO/KTO
      image: "image_url"          # For VLM tasks
      audio: "audio_path"         # For audio tasks

  # Modality-specific preprocessing
  preprocessing:
    max_seq_length: 4096
    image_size: [336, 336]        # For vision tasks
    sample_rate: 16000            # For audio tasks
    augmentation: true            # Data augmentation
```

### 2.3 Data Format Support by Task

| Task Category | Supported Formats | Description |
|---|---|---|
| **text/chat** | `chatml`, `sharegpt`, `openai`, `llama3`, `vicuna`, `zephyr` | Multi-turn with roles |
| **text/instruction** | `alpaca`, `dolly`, `openorca`, `oasst`, `custom` | Single-turn instruction/response |
| **text/completion** | `raw`, `jsonl`, `txt`, `parquet` | Plain text for continued pretraining |
| **text/code** | `code_alpaca`, `commitpack`, `starcoder`, `custom` | Code instruction/completion pairs |
| **text/dpo** | `dpo_pairs`, `ultrafeedback`, `orca_dpo`, `custom` | Chosen/rejected response pairs |
| **text/classification** | `csv`, `jsonl`, `tsv` with label column | Text + label pairs |
| **text/ner** | `conll`, `jsonl_spans`, `iob2` | Token-level annotation |
| **text/embedding** | `triplet`, `pair`, `scored_pair` | Contrastive pairs/triplets |
| **vision/classification** | `imagefolder`, `csv+images`, `hf_dataset` | Image + label |
| **vision/detection** | `coco`, `voc`, `yolo_txt` | Image + bounding boxes |
| **vision/segmentation** | `coco_seg`, `ade20k`, `cityscapes` | Image + masks |
| **vision/generation** | `dreambooth`, `lora_sd`, `textual_inversion` | Images + captions/concepts |
| **audio/asr** | `librispeech`, `common_voice`, `custom_audio` | Audio + transcript |
| **audio/tts** | `ljspeech`, `vctk`, `custom_tts` | Text + audio pairs |
| **multimodal/vlm** | `llava`, `sharegpt_vision`, `internvl`, `custom_vlm` | Image + conversation |
| **tabular/*` | `csv`, `parquet`, `tsv`, `feather`, `arrow` | Structured tabular data |

---

## 3. Expanded Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                         ForgeML CLI (Typer + Rich)                        │
│  forge data | forge train | forge eval | forge convert | forge serve     │
│  forge publish | forge monitor | forge run | forge hardware | forge chat  │
└──────────────────────────────┬───────────────────────────────────────────┘
                               │
              ┌────────────────┼────────────────────┐
              ▼                ▼                    ▼
   ┌───────────────┐  ┌─────────────┐     ┌──────────────┐
   │ Task Resolver  │  │ Config Mgr  │     │ Hardware Det  │
   │ (task taxonomy)│  │ (YAML+JSON  │     │ (GPU/CPU/MPS) │
   │               │  │  Schema)    │     │              │
   └───────┬───────┘  └──────┬──────┘     └──────┬───────┘
           │                 │                    │
           ▼                 ▼                    ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                      Backend Abstraction Layer                            │
│                                                                          │
│ ┌────────────┐ ┌────────────┐ ┌────────────┐ ┌────────────┐            │
│ │ Text/LLM   │ │ Vision     │ │ Audio      │ │ Multimodal │            │
│ │            │ │            │ │            │ │            │            │
│ │ Unsloth    │ │ timm       │ │ Whisper    │ │ LLaVA      │            │
│ │ TRL/SFT    │ │ torchvision│ │ Coqui TTS  │ │ InternVL   │            │
│ │ Axolotl    │ │ Ultralytics│ │ AudioCraft │ │ Qwen-VL    │            │
│ │ torchtune  │ │ HF ViT     │ │ SpeechBrain│ │ Florence   │            │
│ │ LLaMA-Fac  │ │ Diffusers  │ │ Bark       │ │ Idefics    │            │
│ │ sentence-  │ │ SAM        │ │            │ │            │            │
│ │ transformers│ │            │ │            │ │            │            │
│ └────────────┘ └────────────┘ └────────────┘ └────────────┘            │
│                                                                          │
│ ┌────────────┐ ┌────────────┐ ┌────────────┐                           │
│ │ Tabular/   │ │ Eval       │ │ Data       │                           │
│ │ Classical  │ │ Engine     │ │ Pipeline   │                           │
│ │            │ │            │ │            │                           │
│ │ sklearn    │ │ lm-eval    │ │ HF datasets│                           │
│ │ XGBoost    │ │ HELM       │ │ DVC        │                           │
│ │ LightGBM   │ │ MMLU       │ │ Cleanlab   │                           │
│ │ CatBoost   │ │ VLMEvalKit │ │ Albumentati│                           │
│ │ Prophet    │ │ OpenCompass │ │ audiomente │                           │
│ └────────────┘ └────────────┘ └────────────┘                           │
└──────────────────────────────┬───────────────────────────────────────────┘
                               │
          ┌────────────────────┼─────────────────────┐
          ▼                    ▼                     ▼
┌──────────────────┐ ┌──────────────────┐ ┌──────────────────┐
│   Monitoring      │ │   Conversion     │ │   Publishing     │
│                  │ │                  │ │                  │
│   MLflow         │ │   llama.cpp      │ │   HF Hub         │
│   TensorBoard    │ │   (GGUF native)  │ │   Ollama Registry│
│   W&B Free       │ │   ONNX           │ │   ModelScope     │
│   ClearML        │ │   SafeTensors    │ │   Docker/OCI     │
│                  │ │   CoreML         │ │                  │
│                  │ │   TFLite         │ │                  │
│                  │ │   AWQ / GPTQ     │ │                  │
│                  │ │   ExLlamaV2      │ │                  │
└──────────────────┘ └──────────────────┘ └──────────────────┘
```

---

## 4. llama.cpp First-Class Integration

### 4.1 Why llama.cpp Deserves First-Class Status

llama.cpp is the dominant inference engine for local/edge LLM deployment. It powers Ollama, LM Studio, Jan, GPT4All, and hundreds of other tools. ForgeML treats it as a core subsystem, not an afterthought.

**ForgeML wraps llama.cpp for:**
- GGUF conversion and quantization (all quant types)
- Perplexity benchmarking directly on GGUF models
- Local inference and chat directly from CLI
- Ollama Modelfile generation and registration
- imatrix (importance matrix) generation for optimal quantization
- LoRA adapter conversion and application in GGUF format
- Vision model (LLaVA) GGUF support
- Server mode with OpenAI-compatible API

### 4.2 llama.cpp Configuration Block

```yaml
# forge.yaml — llama.cpp configuration section

llamacpp:
  # Path to llama.cpp installation (auto-detected or manual)
  path: "~/.forgeml/llama.cpp"        # Auto-cloned and built on first use
  
  # Build configuration
  build:
    backend: "auto"                    # auto | cuda | rocm | metal | vulkan | cpu
    cuda_architectures: "auto"         # auto | "86;89" (for specific GPUs)
    cmake_args: []                     # Extra CMake flags
    rebuild_on_update: true            # Auto-rebuild when llama.cpp is updated
  
  # Default conversion settings
  conversion:
    output_dir: "./models/gguf"
    default_type: "f16"                # f32 | f16 | bf16 | q8_0 (for initial conversion)
    vocab_type: "auto"                 # auto | spm | bpe | hfft
    pad_vocab: false
    
  # Default quantization settings
  quantization:
    default_method: "q4_k_m"           # See full quant table in 4.3
    imatrix:
      enabled: true                    # Generate importance matrix for better quant quality
      dataset: "auto"                  # auto = use calibration dataset, or path to .txt
      chunks: 512
      output: "./models/gguf/imatrix.dat"
    
    # Batch quantization — produce multiple quant levels at once
    batch_quants:
      - "q4_k_m"
      - "q5_k_m"  
      - "q8_0"
    
    # Per-tensor quantization overrides
    tensor_overrides: null             # Path to tensor type override YAML
  
  # Inference / chat defaults
  inference:
    ctx_size: 4096                     # Context window size
    n_gpu_layers: -1                   # -1 = offload all to GPU, 0 = CPU only
    threads: "auto"                    # auto = cpu_count / 2
    batch_size: 512                    # Prompt processing batch size
    flash_attention: true              # Use flash attention if available
    mmap: true                         # Memory-map the model
    mlock: false                       # Lock model in RAM
    numa: "auto"                       # NUMA strategy: auto | distribute | isolate | numactl
    
    # Sampling defaults
    sampling:
      temperature: 0.7
      top_p: 0.9
      top_k: 40
      min_p: 0.05
      repeat_penalty: 1.1
      seed: -1                         # -1 = random
  
  # Server mode defaults
  server:
    host: "127.0.0.1"
    port: 8080
    api_key: null                      # Optional API key
    embedding: false                   # Enable embedding endpoint
    parallel: 4                        # Number of parallel request slots
    continuous_batching: true
    
  # Perplexity benchmarking
  benchmark:
    dataset: "wikitext"                # wikitext | custom path
    context_size: 512
    stride: 256
    threads: "auto"
```

### 4.3 Complete GGUF Quantization Reference

ForgeML exposes every llama.cpp quantization type with guidance:

| Quant Type | Bits/Weight | Model Size (7B) | Quality | Speed | Use Case |
|---|---|---|---|---|---|
| `f32` | 32.0 | ~28 GB | Lossless | Slowest | Reference / debugging |
| `f16` | 16.0 | ~14 GB | Lossless | Baseline | Full-precision inference |
| `bf16` | 16.0 | ~14 GB | Lossless | Baseline | BFloat16 hardware |
| `q8_0` | 8.0 | ~7.5 GB | Near-lossless | Fast | Best quality at reduced size |
| `q6_k` | 6.5 | ~5.5 GB | Excellent | Fast | Quality-focused deployment |
| `q5_k_m` | 5.5 | ~4.8 GB | Very good | Fast | Great quality/size balance |
| `q5_k_s` | 5.5 | ~4.6 GB | Good | Fast | Slightly smaller q5 |
| `q5_0` | 5.0 | ~4.5 GB | Good | Fast | Legacy q5 |
| `q4_k_m` | 4.5 | ~4.1 GB | Good | Very fast | **Recommended default** |
| `q4_k_s` | 4.5 | ~3.9 GB | Decent | Very fast | Tighter memory |
| `q4_0` | 4.0 | ~3.8 GB | Decent | Very fast | Legacy q4 |
| `q3_k_m` | 3.5 | ~3.3 GB | Acceptable | Very fast | Memory-constrained |
| `q3_k_s` | 3.5 | ~3.0 GB | Reduced | Very fast | Very tight memory |
| `q2_k` | 2.5 | ~2.5 GB | Poor | Fastest | Extreme compression |
| `iq4_xs` | 4.25 | ~3.9 GB | Good | Fast | imatrix-optimized 4-bit |
| `iq3_xxs` | 3.06 | ~2.7 GB | Decent | Fast | imatrix ultra-small |
| `iq2_xs` | 2.31 | ~2.2 GB | Low | Fast | imatrix extreme compress |
| `iq1_s` | 1.56 | ~1.6 GB | Minimal | Fastest | Research / extreme edge |

### 4.4 llama.cpp CLI Commands

```bash
# ─── CONVERSION ───────────────────────────────────────────
# Convert HF model to GGUF (initial F16 conversion)
forge convert gguf \
  --model ./models/merged \
  --output ./models/gguf/model-f16.gguf \
  --type f16 \
  --vocab-type auto

# Convert with custom vocab handling (for unusual tokenizers)
forge convert gguf \
  --model ./models/merged \
  --type f16 \
  --pad-vocab \
  --vocab-type bpe

# ─── QUANTIZATION ─────────────────────────────────────────
# Quantize to a single format
forge convert quantize \
  --input ./models/gguf/model-f16.gguf \
  --output ./models/gguf/model-q4_k_m.gguf \
  --quant q4_k_m

# Batch quantize to multiple formats at once
forge convert quantize \
  --input ./models/gguf/model-f16.gguf \
  --output-dir ./models/gguf/ \
  --quant q4_k_m,q5_k_m,q8_0 \
  --naming "{model}-{quant}.gguf"

# ─── IMPORTANCE MATRIX (for optimal quantization) ────────
# Generate imatrix from calibration data
forge convert imatrix \
  --model ./models/gguf/model-f16.gguf \
  --dataset ./data/calibration.txt \
  --output ./models/gguf/imatrix.dat \
  --ctx-size 512 \
  --chunks 512

# Quantize using imatrix for better quality
forge convert quantize \
  --input ./models/gguf/model-f16.gguf \
  --output ./models/gguf/model-iq4_xs.gguf \
  --quant iq4_xs \
  --imatrix ./models/gguf/imatrix.dat

# ─── LORA IN GGUF FORMAT ─────────────────────────────────
# Convert LoRA adapter to GGUF format
forge convert gguf-lora \
  --base-model ./models/gguf/model-f16.gguf \
  --lora ./models/checkpoints/adapter \
  --output ./models/gguf/lora-adapter.gguf

# Merge LoRA into base GGUF (bake it in)
forge convert gguf-merge \
  --base ./models/gguf/model-f16.gguf \
  --lora ./models/gguf/lora-adapter.gguf \
  --output ./models/gguf/model-merged-f16.gguf \
  --threads 8

# ─── VISION MODEL (LLaVA) GGUF ───────────────────────────
# Convert vision-language model to GGUF (separate projector)
forge convert gguf-vision \
  --model ./models/llava-merged \
  --output-dir ./models/gguf/ \
  --type f16 \
  --projector-type mmproj
# Produces: model-f16.gguf + mmproj-f16.gguf

# ─── BENCHMARKING ─────────────────────────────────────────
# Perplexity benchmark on GGUF
forge eval gguf-perplexity \
  --model ./models/gguf/model-q4_k_m.gguf \
  --dataset wikitext \
  --ctx-size 512 \
  --threads 8

# Compare perplexity across quantization levels
forge eval gguf-compare \
  --models ./models/gguf/model-q4_k_m.gguf,./models/gguf/model-q5_k_m.gguf,./models/gguf/model-q8_0.gguf \
  --dataset wikitext

# ─── INFERENCE / CHAT ─────────────────────────────────────
# Interactive chat with GGUF model
forge chat \
  --model ./models/gguf/model-q4_k_m.gguf \
  --ctx-size 4096 \
  --gpu-layers -1 \
  --system "You are a helpful assistant."

# Chat with vision model
forge chat \
  --model ./models/gguf/model-f16.gguf \
  --mmproj ./models/gguf/mmproj-f16.gguf \
  --image ./test-image.jpg \
  --ctx-size 4096

# ─── SERVER MODE ──────────────────────────────────────────
# Start OpenAI-compatible API server
forge serve llamacpp \
  --model ./models/gguf/model-q4_k_m.gguf \
  --host 0.0.0.0 \
  --port 8080 \
  --ctx-size 4096 \
  --parallel 4 \
  --gpu-layers -1 \
  --flash-attention \
  --api-key "optional-key"

# ─── OLLAMA INTEGRATION ──────────────────────────────────
# Generate Ollama Modelfile and register
forge serve ollama \
  --model ./models/gguf/model-q4_k_m.gguf \
  --name "my-model" \
  --system "You are a helpful assistant." \
  --template llama3 \
  --parameters "temperature 0.7\ntop_p 0.9\nstop <|eot_id|>" \
  --license "Apache 2.0" \
  --tag "latest,q4_k_m"

# Auto-generate Modelfile from model metadata
forge serve ollama \
  --model ./models/gguf/model-q4_k_m.gguf \
  --name "my-model" \
  --auto-detect    # reads chat template from GGUF metadata
```

### 4.5 Ollama Modelfile Generation

ForgeML auto-generates Ollama Modelfiles from model metadata:

```yaml
# Config section for Ollama Modelfile generation
ollama:
  name: "my-chatbot"
  
  # Auto-detect from GGUF metadata or specify manually
  template: "auto"   # auto | llama3 | chatml | mistral | phi3 | gemma | custom
  
  # Custom template (if template: custom)
  custom_template: |
    {{- if .System }}<|system|>
    {{ .System }}<|end|>
    {{- end }}
    <|user|>
    {{ .Prompt }}<|end|>
    <|assistant|>
    {{ .Response }}<|end|>
  
  # System prompt baked into Modelfile
  system: "You are a helpful customer support assistant for Acme Corp."
  
  # Model parameters
  parameters:
    temperature: 0.7
    top_p: 0.9
    top_k: 40
    repeat_penalty: 1.1
    num_ctx: 4096
    num_predict: -1
    stop:
      - "<|eot_id|>"
      - "<|end|>"
  
  # Adapter (optional — for LoRA without merging)
  adapter: null       # Path to GGUF LoRA adapter
  
  # Metadata
  license: "Apache 2.0"
  readme: |
    # My Chatbot
    Finetuned on customer support data using ForgeML.
```

### 4.6 Auto-Build & Dependency Management

```python
# forge/llamacpp/manager.py — Auto-manage llama.cpp installation

class LlamaCppManager:
    """Manages llama.cpp clone, build, and updates."""
    
    DEFAULT_PATH = Path.home() / ".forgeml" / "llama.cpp"
    REPO_URL = "https://github.com/ggerganov/llama.cpp"
    
    def ensure_installed(self) -> Path:
        """Clone + build if missing, update if stale."""
        if not self.is_installed():
            self.clone_and_build()
        return self.binary_path()
    
    def detect_backend(self) -> str:
        """Auto-detect best compute backend."""
        if self._has_nvidia_gpu():
            return "cuda"
        elif self._has_amd_gpu():
            return "rocm"
        elif self._is_apple_silicon():
            return "metal"
        elif self._has_vulkan():
            return "vulkan"
        return "cpu"
    
    def build(self, backend: str = "auto"):
        """Build llama.cpp with optimal flags."""
        if backend == "auto":
            backend = self.detect_backend()
        
        cmake_flags = {
            "cuda":   ["-DGGML_CUDA=ON"],
            "rocm":   ["-DGGML_HIP=ON"],
            "metal":  ["-DGGML_METAL=ON"],
            "vulkan": ["-DGGML_VULKAN=ON"],
            "cpu":    ["-DGGML_BLAS=ON", "-DGGML_BLAS_VENDOR=OpenBLAS"],
        }
        # cmake -B build {flags} && cmake --build build -j$(nproc)
    
    def available_binaries(self) -> dict:
        """List all built binaries and their capabilities."""
        return {
            "llama-cli":         "Interactive chat / completion",
            "llama-server":      "OpenAI-compatible API server",
            "llama-quantize":    "Model quantization",
            "llama-perplexity":  "Perplexity benchmarking",
            "llama-imatrix":     "Importance matrix generation",
            "llama-gguf-split":  "Split/merge large GGUF files",
            "llama-export-lora": "Export LoRA to GGUF",
            "llama-llava-cli":   "Vision model inference",
            "convert_hf_to_gguf.py": "HF → GGUF conversion",
        }
```

---

## 5. Library Comparison by Modality

### 5.1 LLM / Text Backends

| Criteria | Unsloth | HF TRL | Axolotl | torchtune | LLaMA-Factory |
|---|---|---|---|---|---|
| **License** | Apache 2.0 | Apache 2.0 | Apache 2.0 | BSD-3 | Apache 2.0 |
| **Speed (LoRA)** | ~2x faster | Baseline | ~1.1x | ~1x | ~1.1x |
| **VRAM efficiency** | ~60% less | Baseline | ~10-20% less | ~10% less | ~10-20% less |
| **Chat/Instruction** | ★★★★★ | ★★★★★ | ★★★★★ | ★★★★ | ★★★★★ |
| **DPO/RLHF/PPO** | DPO only | Full suite | DPO, RLHF | DPO | DPO, PPO, KTO |
| **Code finetuning** | ★★★★ | ★★★★★ | ★★★★ | ★★★ | ★★★★ |
| **Vision-Language** | Llama 3.2 Vision | Via Idefics | Limited | Llama 3.2 | LLaVA, Qwen-VL |
| **Embedding models** | No | No | No | No | No (use sentence-transformers) |
| **Continued pretrain** | ★★★★ | ★★★★★ | ★★★★ | ★★★★ | ★★★★ |
| **GGUF export** | Built-in | Manual | Manual | Manual | Manual |
| **Distributed** | Limited | FSDP, DeepSpeed | DeepSpeed | FSDP | DeepSpeed, FSDP |
| **Best for** | Fast single-GPU | Full RLHF, research | Config sweeps | Meta models | Broadest model support |

### 5.2 Vision Backends

| Criteria | torchvision + timm | Ultralytics (YOLO) | HF Transformers (ViT) | Diffusers (SD) |
|---|---|---|---|---|
| **License** | BSD-3 / Apache 2.0 | AGPL-3.0 | Apache 2.0 | Apache 2.0 |
| **Classification** | ★★★★★ | ★★★ | ★★★★★ | — |
| **Object detection** | ★★★★ | ★★★★★ | ★★★★ | — |
| **Segmentation** | ★★★★ | ★★★★★ | ★★★★ (SAM) | — |
| **Image generation** | — | — | — | ★★★★★ |
| **ONNX export** | ★★★★ | ★★★★★ | ★★★★ | ★★★ |
| **GGUF support** | — | — | — | — |
| **Mobile deploy** | CoreML, TFLite | CoreML, TFLite, NCNN | ONNX | — |
| **Best for** | Research, flexibility | Production detection | Pretrained ViTs | SD finetuning |

### 5.3 Audio Backends

| Criteria | HF Whisper | SpeechBrain | Coqui TTS | AudioCraft |
|---|---|---|---|---|
| **License** | MIT | Apache 2.0 | MPL 2.0 | MIT |
| **ASR (speech-to-text)** | ★★★★★ | ★★★★ | — | — |
| **TTS (text-to-speech)** | — | ★★★ | ★★★★★ | — |
| **Audio classification** | — | ★★★★★ | — | — |
| **Speaker ID** | — | ★★★★★ | — | — |
| **Music generation** | — | — | — | ★★★★★ |
| **Finetuning support** | HF Trainer | Custom | Custom | Limited |
| **Best for** | ASR finetuning | Full audio pipeline | Production TTS | Music/audio gen |

### 5.4 Multimodal Backends

| Criteria | LLaVA | InternVL | Qwen-VL/Qwen2-VL | Florence-2 |
|---|---|---|---|---|
| **License** | Apache 2.0 | MIT | Apache 2.0 | MIT |
| **Image understanding** | ★★★★ | ★★★★★ | ★★★★★ | ★★★★ |
| **Video understanding** | Limited | ★★★★ | ★★★★ | ★★★ |
| **Document OCR** | Limited | ★★★★ | ★★★★ | ★★★★★ |
| **Finetuning ease** | ★★★★★ | ★★★★ | ★★★★ | ★★★ |
| **GGUF support** | Yes (llama.cpp) | Community | Community | No |
| **HF integration** | ★★★★★ | ★★★★★ | ★★★★★ | ★★★★★ |
| **Best for** | VLM finetuning | SOTA benchmarks | Broad capabilities | Document AI |

### 5.5 Classical ML & Tabular

| Criteria | scikit-learn | XGBoost | LightGBM | CatBoost | Prophet | statsmodels |
|---|---|---|---|---|---|---|
| **License** | BSD-3 | Apache 2.0 | MIT | Apache 2.0 | MIT | BSD-3 |
| **Classification** | ★★★★★ | ★★★★★ | ★★★★★ | ★★★★★ | — | — |
| **Regression** | ★★★★★ | ★★★★★ | ★★★★★ | ★★★★★ | — | ★★★★ |
| **Clustering** | ★★★★★ | — | — | — | — | — |
| **Time series** | ★★★ | ★★★ | ★★★ | ★★★ | ★★★★★ | ★★★★ |
| **Anomaly detection** | ★★★★ | ★★★ | ★★★ | ★★★ | — | — |
| **ONNX export** | Via sklearn-onnx | Native | Via onnxmltools | Native | — | — |
| **GPU** | No | Yes | Yes | Yes | No | No |

### 5.6 Embedding & Retrieval Backends

| Criteria | sentence-transformers | HF Transformers | FlagEmbedding | FastEmbed |
|---|---|---|---|---|
| **License** | Apache 2.0 | Apache 2.0 | MIT | Apache 2.0 |
| **Contrastive training** | ★★★★★ | ★★★ | ★★★★★ | — |
| **Matryoshka embeddings** | ★★★★ | — | ★★★★ | — |
| **ONNX export** | ★★★★ | ★★★★ | ★★★★ | Native |
| **Best for** | Embedding finetune | Base models | SOTA retrieval | Fast inference |

---

## 6. Expanded CLI Command Design

```
forge — Universal ML & LLM Training Toolkit

TOP-LEVEL:
  forge init                        Initialize project (templates per task type)
  forge hardware                    Hardware detection and recommendations
  forge chat                        Interactive chat with any model (HF, GGUF, API)

DATA PIPELINE:
  forge data pull                   Download datasets (HF Hub, URLs, local)
  forge data inspect                Show dataset statistics, samples, label distribution
  forge data prepare                Format, tokenize, split, augment datasets
  forge data validate               Data quality analysis (Cleanlab)
  forge data version                Snapshot with DVC
  forge data convert                Convert between formats (csv↔parquet↔jsonl↔arrow)
  forge data template               Generate dataset templates for each task type
  forge data augment                Augment data (text: back-translation, paraphrase;
                                    vision: Albumentations; audio: audiomentations)

TRAINING:
  forge train llm                   Text LLM finetuning (all text/* tasks)
    --task chat|instruction|completion|code|dpo|rlhf|kto|orpo|classification|ner|
           summarization|translation|qa|embedding|retrieval
    --backend unsloth|trl|axolotl|torchtune|llamafactory|sentence-transformers

  forge train vision                Vision model training
    --task classification|object_detection|segmentation|generation|ocr|depth
    --backend torchvision|timm|ultralytics|diffusers|transformers

  forge train audio                 Audio model training
    --task asr|tts|classification|speaker_id|music_generation
    --backend whisper|speechbrain|coqui|audiocraft

  forge train multimodal            Multimodal model training
    --task vlm|alm|image_text_matching|video_understanding|document_understanding
    --backend llava|internvl|qwen_vl|florence

  forge train ml                    Classical ML training
    --task classify|regress|cluster|anomaly|time_series|recommendation
    --backend sklearn|xgboost|lightgbm|catboost|prophet

EVALUATION:
  forge eval llm                    LLM benchmarks (lm-eval-harness, OpenCompass)
  forge eval vision                 Vision benchmarks (accuracy, mAP, mIoU)
  forge eval audio                  Audio benchmarks (WER, MOS)
  forge eval multimodal             VLM benchmarks (VLMEvalKit, MMBench, MMMU)
  forge eval ml                     Classical ML metrics (accuracy, F1, AUC, RMSE)
  forge eval gguf-perplexity        GGUF perplexity via llama.cpp
  forge eval gguf-compare           Compare multiple GGUF quant levels
  forge eval gguf-benchmark         Inference speed benchmark (tokens/sec)

CONVERSION:
  forge convert gguf                HF → GGUF (via llama.cpp convert_hf_to_gguf.py)
  forge convert quantize            Quantize GGUF (all quant types)
  forge convert imatrix             Generate importance matrix for quantization
  forge convert gguf-lora           Convert LoRA adapter to GGUF
  forge convert gguf-merge          Merge LoRA into base GGUF
  forge convert gguf-vision         Convert VLM to GGUF + mmproj
  forge convert gguf-split          Split large GGUF into shards
  forge convert safetensors         Convert to SafeTensors
  forge convert onnx                Export to ONNX (all modalities)
  forge convert coreml              Export to CoreML (Apple)
  forge convert tflite              Export to TFLite (mobile/edge)
  forge convert merge-lora          Merge LoRA adapters into base model (HF format)
  forge convert awq                 AWQ quantization (GPU inference)
  forge convert gptq                GPTQ quantization (GPU inference)

SERVING:
  forge serve llamacpp              llama.cpp server (OpenAI-compat API)
  forge serve ollama                Create Ollama model and serve
  forge serve vllm                  vLLM server (high-throughput)
  forge serve tgi                   HF Text Generation Inference
  forge serve onnx                  ONNX Runtime server
  forge serve triton                Triton Inference Server (multi-model)
  forge serve gradio                Quick Gradio demo UI

PUBLISHING:
  forge publish hf                  Push to HuggingFace Hub
  forge publish ollama              Push to Ollama library
  forge publish modelscope          Push to ModelScope
  forge publish docker              Package as Docker/OCI container
  forge publish modelcard           Auto-generate model card

MONITORING:
  forge monitor start               Launch MLflow / TensorBoard / W&B
  forge monitor compare             Compare runs side-by-side
  forge monitor export              Export metrics as CSV/JSON

PIPELINE:
  forge run <pipeline.yaml>         Execute multi-step pipeline
```

---

## 7. Complete Configuration Examples

### 7.1 Chat Finetuning (Unsloth + GGUF export)

```yaml
task:
  type: "text/chat"
  format: "chatml"
  template:
    system: "You are a helpful customer support agent for TechCorp."
    roles:
      user: "user"
      assistant: "assistant"

model:
  base: "meta-llama/Llama-3.1-8B-Instruct"

dataset:
  source: "my-org/support-conversations"
  split: "train"
  validation_split: 0.05
  max_samples: null

training:
  backend: "unsloth"
  method: "sft"
  lora:
    enabled: true
    rank: 32
    alpha: 64
    dropout: 0.05
    target_modules: "auto"
  quantization: "4bit"
  epochs: 3
  batch_size: 4
  gradient_accumulation_steps: 4
  learning_rate: 2e-4
  lr_scheduler: "cosine"
  warmup_ratio: 0.03
  max_seq_length: 4096
  optimizer: "adamw_8bit"
  gradient_checkpointing: true
  mixed_precision: "bf16"

output:
  dir: "./models/checkpoints"
  merge_lora: true
  export:
    - format: "safetensors"
      path: "./models/merged"
    - format: "gguf"
      quant: ["q4_k_m", "q5_k_m", "q8_0"]
      imatrix: true
      path: "./models/gguf/"

ollama:
  name: "techcorp-support"
  template: "auto"
  system: "You are a helpful customer support agent for TechCorp."
  parameters:
    temperature: 0.7
    num_ctx: 4096
```

### 7.2 Instruction Finetuning (TRL + DPO)

```yaml
task:
  type: "text/dpo"
  format: "dpo_pairs"
  template:
    columns:
      prompt: "instruction"
      chosen: "preferred_response"
      rejected: "rejected_response"

model:
  base: "mistralai/Mistral-7B-Instruct-v0.3"

dataset:
  source: "argilla/ultrafeedback-binarized-preferences-cleaned"
  split: "train"

training:
  backend: "trl"
  method: "dpo"
  dpo:
    beta: 0.1
    loss_type: "sigmoid"     # sigmoid | hinge | ipo | kto_pair
    reference_free: false
    label_smoothing: 0.0
  lora:
    enabled: true
    rank: 16
    alpha: 32
  quantization: "4bit"
  epochs: 1
  batch_size: 2
  gradient_accumulation_steps: 8
  learning_rate: 5e-5
  max_seq_length: 2048
  max_prompt_length: 1024
```

### 7.3 Code Model Finetuning

```yaml
task:
  type: "text/code"
  format: "code_alpaca"
  template:
    columns:
      instruction: "prompt"
      output: "completion"
      language: "language"      # Optional metadata column
  preprocessing:
    max_seq_length: 8192        # Longer context for code
    strip_comments: false
    normalize_indentation: true

model:
  base: "Qwen/Qwen2.5-Coder-7B-Instruct"

training:
  backend: "unsloth"
  method: "sft"
  lora:
    enabled: true
    rank: 64                    # Higher rank for code tasks
    alpha: 128
  quantization: "4bit"
  epochs: 2
  batch_size: 2
  learning_rate: 1e-4
  max_seq_length: 8192
```

### 7.4 Vision-Language Model (LLaVA-style)

```yaml
task:
  type: "multimodal/vlm"
  format: "llava"
  template:
    columns:
      image: "image"
      conversations: "conversations"
  preprocessing:
    image_size: [336, 336]
    image_aspect_ratio: "pad"   # pad | resize | anyres
    max_seq_length: 2048

model:
  base: "llava-hf/llava-v1.6-mistral-7b-hf"
  vision_tower: "openai/clip-vit-large-patch14-336"  # Or auto-detect
  freeze_vision: true           # Freeze vision encoder initially
  freeze_llm: false

dataset:
  source: "my-org/product-images-qa"
  split: "train"

training:
  backend: "transformers"       # HF Trainer for VLM
  method: "sft"
  lora:
    enabled: true
    rank: 32
    target_modules: ["q_proj", "v_proj", "k_proj", "o_proj"]
  epochs: 3
  batch_size: 2
  gradient_accumulation_steps: 8
  learning_rate: 2e-5
  mixed_precision: "bf16"

output:
  merge_lora: true
  export:
    - format: "safetensors"
    - format: "gguf-vision"     # Produces model.gguf + mmproj.gguf
      quant: "q4_k_m"
```

### 7.5 Speech Recognition (Whisper Finetuning)

```yaml
task:
  type: "audio/asr"
  format: "common_voice"
  template:
    columns:
      audio: "audio"
      transcript: "sentence"
      language: "locale"
  preprocessing:
    sample_rate: 16000
    max_duration_seconds: 30
    min_duration_seconds: 0.5
    augmentation:
      noise: true
      speed_perturb: [0.9, 1.1]
      volume_perturb: [-6, 6]   # dB range

model:
  base: "openai/whisper-large-v3"
  language: "ar"                # Arabic
  task_type: "transcribe"       # transcribe | translate

dataset:
  source: "mozilla-foundation/common_voice_16_1"
  subset: "ar"
  split: "train"

training:
  backend: "transformers"
  method: "sft"
  epochs: 5
  batch_size: 8
  gradient_accumulation_steps: 2
  learning_rate: 1e-5
  warmup_steps: 500
  mixed_precision: "fp16"
  eval_strategy: "steps"
  eval_steps: 500
  generation_max_length: 225

evaluation:
  metric: "wer"                 # Word Error Rate
  tasks: ["common_voice_test"]
```

### 7.6 Image Classification (ViT)

```yaml
task:
  type: "vision/classification"
  format: "imagefolder"
  preprocessing:
    image_size: [224, 224]
    augmentation:
      horizontal_flip: true
      random_crop: true
      color_jitter: 0.3
      normalize: "imagenet"     # imagenet | custom

model:
  base: "google/vit-base-patch16-224-in21k"
  num_labels: 10
  classifier_dropout: 0.1

dataset:
  source: "./data/product-images"
  split: "train"
  validation_split: 0.2

training:
  backend: "transformers"
  method: "classification"
  epochs: 20
  batch_size: 32
  learning_rate: 5e-5
  weight_decay: 0.01
  lr_scheduler: "cosine"
  early_stopping:
    patience: 5
    metric: "eval_accuracy"

output:
  export:
    - format: "safetensors"
    - format: "onnx"
    - format: "coreml"          # For iOS deployment
    - format: "tflite"          # For Android deployment
```

### 7.7 Object Detection (YOLOv8)

```yaml
task:
  type: "vision/object_detection"
  format: "yolo_txt"
  preprocessing:
    image_size: [640, 640]
    augmentation:
      mosaic: true
      mixup: 0.1
      hsv_h: 0.015
      hsv_s: 0.7
      hsv_v: 0.4
      flip_lr: 0.5

model:
  base: "yolov8m.pt"           # nano/small/medium/large/xlarge
  num_classes: 5
  class_names: ["car", "truck", "bus", "person", "bicycle"]

dataset:
  source: "./data/traffic-detection"
  split: "train"

training:
  backend: "ultralytics"
  epochs: 100
  batch_size: 16
  image_size: 640
  optimizer: "auto"
  patience: 50

output:
  export:
    - format: "pytorch"
    - format: "onnx"
    - format: "coreml"
    - format: "tflite"
    - format: "ncnn"            # For embedded / mobile
```

### 7.8 Image Generation (Stable Diffusion LoRA)

```yaml
task:
  type: "vision/generation"
  format: "dreambooth"
  template:
    instance_prompt: "a photo of sks dog"
    class_prompt: "a photo of dog"
  preprocessing:
    image_size: [1024, 1024]
    center_crop: true

model:
  base: "stabilityai/stable-diffusion-xl-base-1.0"
  vae: "madebyollin/sdxl-vae-fp16-fix"

dataset:
  source: "./data/my-dog-photos"
  class_data_dir: "./data/class-dogs"     # Prior preservation
  num_class_images: 200

training:
  backend: "diffusers"
  method: "lora"                # lora | dreambooth | textual_inversion
  lora:
    rank: 32
    alpha: 32
    target_modules: ["to_k", "to_v", "to_q", "to_out.0"]
  epochs: null
  max_train_steps: 1000
  batch_size: 1
  gradient_accumulation_steps: 4
  learning_rate: 1e-4
  lr_scheduler: "constant_with_warmup"
  warmup_steps: 100
  mixed_precision: "fp16"
  prior_preservation: true
  prior_loss_weight: 1.0
```

### 7.9 Text Embedding Model

```yaml
task:
  type: "text/embedding"
  format: "triplet"             # triplet | pair | scored_pair
  template:
    columns:
      anchor: "query"
      positive: "positive_passage"
      negative: "negative_passage"    # For triplet format
  preprocessing:
    max_seq_length: 512

model:
  base: "BAAI/bge-base-en-v1.5"

dataset:
  source: "my-org/search-training-data"
  hard_negatives: true
  num_negatives: 7

training:
  backend: "sentence-transformers"
  method: "mnrl"                # mnrl | triplet | contrastive | cosent | matryoshka
  matryoshka:
    dimensions: [768, 512, 256, 128, 64]  # Matryoshka dimensions
  epochs: 3
  batch_size: 32
  learning_rate: 2e-5
  warmup_ratio: 0.1

output:
  export:
    - format: "safetensors"
    - format: "onnx"            # For fast inference
```

### 7.10 Classical ML — Time Series

```yaml
task:
  type: "tabular/time_series"

model:
  backend: "prophet"            # prophet | statsmodels | sklearn | xgboost

dataset:
  source: "./data/sales_history.csv"
  columns:
    date: "date"
    target: "revenue"
    features: ["temperature", "holiday", "promotion"]
  
  split:
    method: "temporal"          # temporal | random
    test_size: 0.2
    date_cutoff: "2024-01-01"

training:
  backend: "prophet"
  prophet:
    seasonality_mode: "multiplicative"
    changepoint_prior_scale: 0.05
    yearly_seasonality: true
    weekly_seasonality: true
    add_regressors: ["temperature", "holiday", "promotion"]
  
  # Alternative: XGBoost with lag features
  # backend: "xgboost"
  # feature_engineering:
  #   lags: [1, 7, 14, 30]
  #   rolling_windows: [7, 14, 30]
  #   date_features: ["day_of_week", "month", "quarter"]

evaluation:
  metrics: ["mae", "rmse", "mape"]
  cross_validation:
    method: "expanding_window"
    initial: "365 days"
    horizon: "30 days"
    period: "30 days"
```

### 7.11 Full Multi-Step Pipeline with llama.cpp

```yaml
name: "complete-llm-pipeline"

steps:
  - name: "prepare-data"
    command: "forge data prepare"
    args:
      input: "./data/raw"
      output: "./data/processed"
      task: "text/chat"
      format: "chatml"
      max_seq_length: 4096

  - name: "train-model"
    command: "forge train llm"
    args:
      config: "configs/train-chat.yaml"
    depends_on: ["prepare-data"]

  - name: "evaluate-hf"
    command: "forge eval llm"
    args:
      model: "./models/merged"
      tasks: "mmlu,hellaswag,arc_easy,truthfulqa,winogrande"
    depends_on: ["train-model"]

  - name: "convert-f16"
    command: "forge convert gguf"
    args:
      model: "./models/merged"
      type: "f16"
      output: "./models/gguf/model-f16.gguf"
    depends_on: ["train-model"]

  - name: "generate-imatrix"
    command: "forge convert imatrix"
    args:
      model: "./models/gguf/model-f16.gguf"
      dataset: "./data/calibration.txt"
      output: "./models/gguf/imatrix.dat"
    depends_on: ["convert-f16"]

  - name: "batch-quantize"
    command: "forge convert quantize"
    args:
      input: "./models/gguf/model-f16.gguf"
      output_dir: "./models/gguf/"
      quant: "q4_k_m,q5_k_m,q8_0,iq4_xs"
      imatrix: "./models/gguf/imatrix.dat"
    depends_on: ["generate-imatrix"]

  - name: "benchmark-quants"
    command: "forge eval gguf-compare"
    args:
      models: "./models/gguf/model-q4_k_m.gguf,./models/gguf/model-q5_k_m.gguf,./models/gguf/model-q8_0.gguf"
      dataset: "wikitext"
    depends_on: ["batch-quantize"]

  - name: "register-ollama"
    command: "forge serve ollama"
    args:
      model: "./models/gguf/model-q4_k_m.gguf"
      name: "my-chatbot"
      auto_detect: true
    depends_on: ["batch-quantize"]

  - name: "publish-hf"
    command: "forge publish hf"
    args:
      model: "./models/merged"
      repo: "my-org/my-chatbot"
      gguf_dir: "./models/gguf/"       # Also upload GGUFs
      model_card: true
      private: false
    depends_on: ["evaluate-hf", "benchmark-quants"]
    when: "evaluate-hf.metrics.mmlu > 0.60"
```

---

## 8. Hardware Recommendations by Task Type

```python
# forge/hardware.py — Task-aware hardware recommendations

TASK_HARDWARE_MATRIX = {
    # ─── Text / LLM ─────────────────────────────────────
    "text/chat": {
        "<=8GB":  {"backend": "unsloth", "quant": "4bit", "model": "<=3B", "seq": 1024},
        "<=16GB": {"backend": "unsloth", "quant": "4bit", "model": "<=7B", "seq": 2048},
        "<=24GB": {"backend": "unsloth", "quant": "4bit", "model": "<=13B", "seq": 4096},
        "<=48GB": {"backend": "trl",     "quant": "4bit", "model": "<=34B", "seq": 4096},
        "<=80GB": {"backend": "trl",     "quant": "none", "model": "<=13B", "seq": 8192},
        "multi":  {"backend": "trl+deepspeed", "model": "<=70B"},
    },
    # ─── Vision ──────────────────────────────────────────
    "vision/classification": {
        "<=4GB":  {"backend": "timm", "model": "efficientnet_b0", "batch": 16},
        "<=8GB":  {"backend": "timm", "model": "vit_base", "batch": 32},
        "<=16GB": {"backend": "timm", "model": "vit_large", "batch": 32},
        "<=24GB": {"backend": "timm", "model": "vit_huge", "batch": 16},
    },
    "vision/generation": {
        "<=8GB":  {"backend": "diffusers", "model": "SD 1.5", "method": "lora", "fp16": True},
        "<=16GB": {"backend": "diffusers", "model": "SDXL", "method": "lora", "fp16": True},
        "<=24GB": {"backend": "diffusers", "model": "SDXL", "method": "dreambooth"},
    },
    # ─── Audio ───────────────────────────────────────────
    "audio/asr": {
        "<=8GB":  {"backend": "whisper", "model": "whisper-small", "batch": 8},
        "<=16GB": {"backend": "whisper", "model": "whisper-medium", "batch": 16},
        "<=24GB": {"backend": "whisper", "model": "whisper-large-v3", "batch": 16},
    },
    # ─── Multimodal ──────────────────────────────────────
    "multimodal/vlm": {
        "<=16GB": {"backend": "transformers", "model": "llava-7b", "quant": "4bit"},
        "<=24GB": {"backend": "transformers", "model": "llava-13b", "quant": "4bit"},
        "<=48GB": {"backend": "transformers", "model": "internvl-26b", "quant": "4bit"},
    },
    # ─── llama.cpp inference (GGUF) ──────────────────────
    "gguf_inference": {
        "8GB_ram":  {"quant": "q4_k_m", "model": "<=7B", "ctx": 2048},
        "16GB_ram": {"quant": "q4_k_m", "model": "<=13B", "ctx": 4096},
        "32GB_ram": {"quant": "q5_k_m", "model": "<=30B", "ctx": 8192},
        "64GB_ram": {"quant": "q8_0",   "model": "<=70B", "ctx": 8192},
    },
}
```

---

## 9. Backend Abstraction — Extended Interface

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

class Modality(Enum):
    TEXT = "text"
    VISION = "vision"
    AUDIO = "audio"
    MULTIMODAL = "multimodal"
    TABULAR = "tabular"

@dataclass
class TrainResult:
    model_path: Path
    metrics: Dict[str, float]
    run_id: str
    backend: str
    task_type: str
    modality: Modality
    config: Dict[str, Any]
    artifacts: Dict[str, Path] = field(default_factory=dict)  # gguf, onnx, etc.

class BaseBackend(ABC):
    """Universal backend interface — all modalities."""
    
    @abstractmethod
    def name(self) -> str: ...
    
    @abstractmethod
    def modality(self) -> Modality: ...
    
    @abstractmethod
    def supported_tasks(self) -> List[str]: ...
    
    @abstractmethod
    def check_requirements(self) -> tuple[bool, str]: ...
    
    @abstractmethod
    def train(self, config: Dict[str, Any]) -> TrainResult: ...
    
    @abstractmethod
    def estimate_resources(self, config: Dict[str, Any]) -> Dict[str, float]:
        """Estimate VRAM, RAM, disk needed."""
        ...

class LLMBackend(BaseBackend):
    """Extended for text/LLM tasks."""
    
    @abstractmethod
    def supported_methods(self) -> List[str]:
        """sft, dpo, rlhf, ppo, kto, orpo, etc."""
        ...
    
    @abstractmethod
    def resume(self, checkpoint: Path, config: Dict) -> TrainResult: ...
    
    @abstractmethod
    def export_gguf(self, model_path: Path, quant: str, output: Path) -> Path:
        """Direct GGUF export if backend supports it (e.g., Unsloth)."""
        ...

class VisionBackend(BaseBackend):
    """Extended for vision tasks."""
    
    @abstractmethod
    def predict(self, model_path: Path, images: List[Path]) -> Any: ...
    
    @abstractmethod
    def export_mobile(self, model_path: Path, format: str, output: Path) -> Path:
        """Export to CoreML, TFLite, NCNN."""
        ...

class AudioBackend(BaseBackend):
    """Extended for audio tasks."""
    
    @abstractmethod
    def transcribe(self, model_path: Path, audio: Path) -> str: ...
    
    @abstractmethod
    def synthesize(self, model_path: Path, text: str, output: Path) -> Path: ...

class MultimodalBackend(BaseBackend):
    """Extended for multimodal tasks."""
    
    @abstractmethod
    def infer(self, model_path: Path, inputs: Dict[str, Any]) -> Any:
        """Accept mixed inputs: text + image, text + audio, etc."""
        ...

class GGUFConverter:
    """First-class GGUF conversion interface wrapping llama.cpp."""
    
    def convert_hf_to_gguf(self, model_path: Path, output: Path, 
                            dtype: str = "f16", vocab_type: str = "auto") -> Path: ...
    
    def quantize(self, input_gguf: Path, output: Path, quant_type: str,
                 imatrix: Optional[Path] = None, threads: int = 0) -> Path: ...
    
    def generate_imatrix(self, model_gguf: Path, dataset: Path, 
                          output: Path, chunks: int = 512) -> Path: ...
    
    def convert_lora(self, base_gguf: Path, lora_path: Path, output: Path) -> Path: ...
    
    def merge_lora(self, base_gguf: Path, lora_gguf: Path, output: Path) -> Path: ...
    
    def convert_vision(self, model_path: Path, output_dir: Path,
                        dtype: str = "f16") -> tuple[Path, Path]:
        """Returns (model_gguf, mmproj_gguf)."""
        ...
    
    def split(self, input_gguf: Path, output_dir: Path, 
              max_size: str = "4G") -> List[Path]: ...
    
    def benchmark_perplexity(self, model_gguf: Path, dataset: str = "wikitext",
                              ctx_size: int = 512) -> Dict[str, float]: ...
    
    def benchmark_speed(self, model_gguf: Path, prompt: str = "",
                         n_predict: int = 128) -> Dict[str, float]:
        """Returns tokens/sec, time to first token, etc."""
        ...
```

---

## 10. Full Library Reference by Modality

### Text / LLM

| Library | License | Purpose |
|---|---|---|
| Unsloth | Apache 2.0 | Fast LoRA/QLoRA finetuning |
| HF Transformers | Apache 2.0 | Model loading, tokenization, base training |
| HF TRL | Apache 2.0 | SFT, DPO, RLHF, PPO, KTO, ORPO |
| HF PEFT | Apache 2.0 | LoRA, QLoRA, adapters |
| HF Accelerate | Apache 2.0 | Multi-GPU, mixed precision |
| Axolotl | Apache 2.0 | Config-driven finetuning |
| torchtune | BSD-3 | Meta's finetuning recipes |
| LLaMA-Factory | Apache 2.0 | Broad model/method support |
| sentence-transformers | Apache 2.0 | Embedding model training |
| FlagEmbedding | MIT | SOTA retrieval/embedding |
| DeepSpeed | Apache 2.0 | ZeRO distributed training |
| bitsandbytes | MIT | GPU quantization (QLoRA) |
| llama.cpp | MIT | GGUF conversion, inference, server |

### Vision

| Library | License | Purpose |
|---|---|---|
| torchvision | BSD-3 | Vision datasets, transforms, models |
| timm | Apache 2.0 | 800+ pretrained image models |
| Ultralytics | AGPL-3.0 | YOLO object detection/segmentation |
| HF Diffusers | Apache 2.0 | Stable Diffusion, image generation |
| Albumentations | MIT | Image augmentation |
| Segment Anything (SAM) | Apache 2.0 | Zero-shot segmentation |
| supervision | MIT | CV annotation & utilities |

### Audio

| Library | License | Purpose |
|---|---|---|
| OpenAI Whisper | MIT | Speech recognition |
| SpeechBrain | Apache 2.0 | Full audio toolkit |
| Coqui TTS | MPL 2.0 | Text-to-speech |
| AudioCraft | MIT | Music generation (Meta) |
| audiomentations | MIT | Audio augmentation |
| librosa | ISC | Audio analysis/features |
| soundfile | BSD-3 | Audio I/O |

### Multimodal

| Library | License | Purpose |
|---|---|---|
| LLaVA | Apache 2.0 | Vision-language model |
| InternVL | MIT | SOTA vision-language |
| Qwen-VL | Apache 2.0 | Broad multimodal |
| Florence-2 | MIT | Document AI + vision |

### Classical ML

| Library | License | Purpose |
|---|---|---|
| scikit-learn | BSD-3 | General ML |
| XGBoost | Apache 2.0 | Gradient boosting |
| LightGBM | MIT | Fast gradient boosting |
| CatBoost | Apache 2.0 | Categorical boosting |
| Prophet | MIT | Time series (Meta) |
| statsmodels | BSD-3 | Statistical modeling |
| Optuna | MIT | Hyperparameter optimization |

### Data

| Library | License | Purpose |
|---|---|---|
| HF Datasets | Apache 2.0 | Dataset loading/processing |
| pandas | BSD-3 | Data manipulation |
| pyarrow | Apache 2.0 | Columnar data |
| DVC | Apache 2.0 | Data versioning |
| Cleanlab | AGPL-3.0 | Data quality |
| Albumentations | MIT | Image augmentation |
| audiomentations | MIT | Audio augmentation |
| nlpaug | MIT | Text augmentation |

### Monitoring & Eval

| Library | License | Purpose |
|---|---|---|
| MLflow | Apache 2.0 | Experiment tracking, model registry |
| TensorBoard | Apache 2.0 | Training visualization |
| W&B (free) | Proprietary (free tier) | Team experiment tracking |
| ClearML | Apache 2.0 | MLOps platform |
| lm-eval-harness | MIT | LLM benchmarks (200+) |
| OpenCompass | Apache 2.0 | Comprehensive LLM eval |
| VLMEvalKit | Apache 2.0 | VLM evaluation |

### Conversion & Serving

| Library | License | Purpose |
|---|---|---|
| llama.cpp | MIT | GGUF conversion/quantization/serving |
| Ollama | MIT | Local LLM serving |
| vLLM | Apache 2.0 | High-throughput LLM serving |
| TGI | Apache 2.0 | HuggingFace serving |
| ONNX | Apache 2.0 | Cross-framework format |
| ONNX Runtime | MIT | ONNX inference |
| HF Optimum | Apache 2.0 | ONNX/OpenVINO export |
| CoreMLTools | BSD-3 | Apple CoreML export |
| TFLite | Apache 2.0 | Mobile/edge inference |
| ExLlamaV2 | MIT | Fast GPU GPTQ inference |

---

## 11. Expanded Roadmap

### Phase 1 — Core Text + llama.cpp (Weeks 1–4)
- CLI skeleton (Typer + Rich), task taxonomy system
- Hardware auto-detection with task-aware recommendations
- Config system (YAML + JSON Schema + task templates)
- Unsloth backend (SFT + QLoRA for text/chat, text/instruction)
- TRL backend (SFT + DPO)
- HF datasets integration with format auto-detection
- MLflow + TensorBoard monitoring
- **Full llama.cpp integration**: auto-install, build, convert, quantize, imatrix, serve
- Ollama Modelfile generation + registration
- `forge init`, `forge train llm`, `forge convert gguf`, `forge convert quantize`, `forge serve llamacpp`, `forge serve ollama`, `forge chat`, `forge hardware`

### Phase 2 — Extended Text + Vision (Weeks 5–8)
- RLHF/PPO/KTO/ORPO via TRL
- Continued pretraining (text/completion)
- Code finetuning (text/code)
- sentence-transformers backend (text/embedding, text/retrieval)
- Vision classification (timm, HF ViT)
- Object detection (Ultralytics YOLO)
- Image generation (Diffusers — LoRA, DreamBooth)
- lm-eval-harness benchmarking
- GGUF perplexity benchmarking + quant comparison
- HuggingFace Hub publishing (with GGUF uploads)
- ONNX export for vision + classical models
- `forge train vision`, `forge eval llm`, `forge eval gguf-*`, `forge publish hf`

### Phase 3 — Audio + Multimodal + Classical (Weeks 9–12)
- Whisper finetuning (audio/asr)
- Coqui TTS finetuning (audio/tts)
- LLaVA / VLM finetuning (multimodal/vlm)
- GGUF vision model export (model + mmproj)
- scikit-learn + XGBoost + LightGBM + CatBoost
- Prophet time series
- Optuna hyperparameter search
- DVC data versioning
- Cleanlab data validation
- Data augmentation (Albumentations, audiomentations, nlpaug)
- VLMEvalKit evaluation
- Pipeline runner (`forge run`)
- `forge train audio`, `forge train multimodal`, `forge train ml`

### Phase 4 — Power + Polish (Weeks 13–16)
- Axolotl, torchtune, LLaMA-Factory backends
- SpeechBrain, AudioCraft backends
- InternVL, Qwen-VL, Florence backends
- NER, summarization, translation, QA tasks
- CoreML + TFLite export
- vLLM serving integration
- Triton Inference Server
- Auto model card generation
- Docker/OCI container packaging
- Interactive TUI mode (Textual)
- Plugin system for community backends
- Comprehensive test suite + CI/CD
- Documentation site (MkDocs Material)
- Gradio demo UI generator

---

## 12. Example End-to-End Workflow (All Modalities)

```bash
# ─── TEXT/CHAT ────────────────────────────────────────────
forge init my-chatbot --template text/chat
forge train llm --backend unsloth --task chat --model meta-llama/Llama-3.1-8B-Instruct
forge convert gguf --model ./models/merged --type f16
forge convert imatrix --model ./models/gguf/model-f16.gguf --dataset auto
forge convert quantize --input ./models/gguf/model-f16.gguf --quant q4_k_m,q5_k_m --imatrix auto
forge eval gguf-compare --models "./models/gguf/*.gguf" --dataset wikitext
forge serve ollama --model ./models/gguf/model-q4_k_m.gguf --name my-chatbot
forge publish hf --model ./models/merged --gguf-dir ./models/gguf/ --repo my-org/my-chatbot

# ─── TEXT/DPO ─────────────────────────────────────────────
forge train llm --backend trl --task dpo --model ./models/merged --dataset ultrafeedback

# ─── TEXT/CODE ────────────────────────────────────────────
forge train llm --backend unsloth --task code --model Qwen/Qwen2.5-Coder-7B-Instruct

# ─── TEXT/EMBEDDING ───────────────────────────────────────
forge train llm --backend sentence-transformers --task embedding --model BAAI/bge-base-en-v1.5

# ─── VISION/CLASSIFICATION ───────────────────────────────
forge init my-classifier --template vision/classification
forge train vision --backend timm --task classification --model vit_base_patch16_224
forge convert onnx --model ./models/best --output ./models/model.onnx

# ─── VISION/DETECTION ────────────────────────────────────
forge train vision --backend ultralytics --task object_detection --model yolov8m.pt
forge convert tflite --model ./models/best --output ./models/model.tflite

# ─── VISION/GENERATION (SD LoRA) ─────────────────────────
forge train vision --backend diffusers --task generation --method lora --model stabilityai/sdxl

# ─── AUDIO/ASR ────────────────────────────────────────────
forge train audio --backend whisper --task asr --model openai/whisper-large-v3 --language ar
forge eval audio --model ./models/best --metric wer

# ─── MULTIMODAL/VLM ──────────────────────────────────────
forge train multimodal --backend llava --task vlm --model llava-hf/llava-v1.6-mistral-7b-hf
forge convert gguf-vision --model ./models/merged --quant q4_k_m
forge chat --model ./models/gguf/model-q4_k_m.gguf --mmproj ./models/gguf/mmproj-f16.gguf

# ─── CLASSICAL ML ─────────────────────────────────────────
forge train ml --backend xgboost --task classify --data sales.csv --target churn
forge eval ml --model ./models/xgb_model --data test.csv --metrics accuracy,f1,auc
forge convert onnx --model ./models/xgb_model --output ./models/model.onnx

# ─── TIME SERIES ──────────────────────────────────────────
forge train ml --backend prophet --task time_series --data revenue.csv --target revenue

# ─── FULL PIPELINE ────────────────────────────────────────
forge run pipeline.yaml
```

---

## 13. Key Design Decisions Summary

| Decision | Choice | Why |
|---|---|---|
| Task taxonomy | Hierarchical `modality/task` | Enables auto-dispatch, clear config, extensible |
| llama.cpp integration | First-class, auto-managed | GGUF is the dominant consumer format; Ollama depends on it |
| llama.cpp installation | Auto-clone + build in `~/.forgeml/` | Zero manual setup; auto-detect GPU backend |
| imatrix by default | Enabled for all quantization | Measurably better quality at same quant level |
| Multi-quant batch | Single command, multiple quant types | Users always want to compare; save time |
| Vision GGUF | Separate model + mmproj files | Matches llama.cpp architecture (LLaVA, etc.) |
| Backend per modality | Separate interfaces | Each modality has unique requirements |
| Config per task | YAML with task-specific schema | Validates early, auto-completes, documents itself |
| AGPL libraries (YOLO) | Optional dependency | Users opt-in knowing license implications |
| Data augmentation | Modality-specific libraries | Albumentations (vision), audiomentations (audio), nlpaug (text) |
| Mobile export | CoreML + TFLite | Covers iOS + Android deployment |
| Embedding training | sentence-transformers | Best-in-class for embedding finetuning |
