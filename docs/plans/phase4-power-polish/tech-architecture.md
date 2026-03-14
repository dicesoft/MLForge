# Phase 4 "Power + Polish" -- Technical Architecture

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [New Training Backends](#2-new-training-backends)
3. [New Text Task Types (NER, Summarization, Translation, QA)](#3-new-text-task-types)
4. [Config Model Extensions](#4-config-model-extensions)
5. [Export: CoreML + TFLite](#5-export-coreml--tflite)
6. [Serving: vLLM, Triton, Gradio](#6-serving-vllm-triton-gradio)
7. [Plugin System](#7-plugin-system)
8. [Model Card Auto-Generation Enhancement](#8-model-card-auto-generation-enhancement)
9. [Docker/OCI Packaging](#9-dockeroci-packaging)
10. [Interactive TUI Mode](#10-interactive-tui-mode)
11. [Lazy Import Strategy](#11-lazy-import-strategy)
12. [Dependency Groups (pyproject.toml)](#12-dependency-groups)
13. [Test Architecture](#13-test-architecture)
14. [CI/CD Pipeline](#14-cicd-pipeline)
15. [Documentation Site (MkDocs Material)](#15-documentation-site)
16. [Exception Hierarchy Extensions](#16-exception-hierarchy-extensions)
17. [Migration & Compatibility](#17-migration--compatibility)

---

## 1. Architecture Overview

Phase 4 builds on the well-established patterns from Phases 1-3. The codebase follows a clean modular architecture:

```
CLI Layer (Typer)  -->  Config Layer (Pydantic)  -->  Backend Layer (ABC)
      |                       |                            |
   thin dispatch          validation              heavy imports (lazy)
      |                       |                            |
  Data Loaders          Task Registry              Backend Registry
                                                   (pkgutil discovery)
```

**Key invariants preserved in Phase 4:**
- Backends self-register via `register_backend()` at module level
- Auto-discovery via `pkgutil.iter_modules()` in `_discover_backends()`
- All heavy imports are lazy (deferred to method body, not module level)
- CLI layer stays thin; business logic in library modules
- `yaml.safe_load()` exclusively, never `shell=True`
- Pydantic v2 for config, dataclasses for simple data
- `ForgeConfig` is the single root configuration passed to all backends

**Current inheritance hierarchy (22 backend files):**
```
BaseBackend (ABC)
  |-- name (abstractproperty)
  |-- supported_tasks (abstractproperty)
  |-- check_requirements() (abstract)
  |-- train() (abstract)
  |-- estimate_resources() (optional, default returns zeros)
  |
  +-- LLMBackend
  |     |-- merge_lora() (abstract)
  |     |-- get_tokenizer() (abstract)
  |     +-- UnslothBackend, TRLBackend, TRL-RL backends, SentenceTransformersBackend
  |
  +-- VisionBackend
  |     |-- export_onnx() (abstract)
  |     +-- VisionClassificationBackend, UltralyticsBackend, DiffusersBackend
  |
  +-- AudioBackend
  |     |-- transcribe() (optional, raises NotImplementedError)
  |     |-- synthesize() (optional, raises NotImplementedError)
  |     +-- WhisperBackend, AudioClassificationBackend
  |
  +-- TabularBackend
  |     |-- predict() (abstract)
  |     |-- feature_importance() (abstract)
  |     |-- export_model() (abstract)
  |     +-- SklearnBackend, XGBoostBackend, LightGBMBackend, CatBoostBackend, ProphetBackend
  |
  +-- MultimodalBackend
        |-- infer() (abstract)
        |-- export_gguf_vision() (optional, raises NotImplementedError)
        +-- LLaVABackend
```

**Task Registry:** `Modality` enum (TEXT, VISION, AUDIO, MULTIMODAL, TABULAR) with `TaskType(modality, subtask)` and `TaskInfo(task_type, description, default_backend, supported_formats)`. Registration via side-effect imports in `tasks/__init__.py`.

**Backend Registry:** `_REGISTRY: dict[str, type[BaseBackend]]` populated by `register_backend()` calls at module level. `_MODALITY_PRIORITY` controls auto-selection order. `_BACKEND_EXTRA_MAP` maps backend names to pip extras for install hints.

Phase 4 adds backends that fit cleanly into these existing ABCs with **no new training base classes** needed.

---

## 2. New Training Backends

### 2.1 Text Backends: Axolotl, torchtune, LLaMA-Factory

All three extend `LLMBackend` -- they provide `merge_lora()` and `get_tokenizer()` alongside `train()`.

**Rationale:** Each wraps a different training framework but operates on the same task types (`text/chat`, `text/instruction`, `text/completion`, `text/dpo`, etc.) and produces the same outputs (HuggingFace model directories with `TrainResult`).

#### Axolotl Backend

```python
# src/forgeml/backends/axolotl.py
from __future__ import annotations

import importlib.util
import logging
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from forgeml.backends.base import LLMBackend, estimate_llm_vram_mb
from forgeml.backends.registry import register_backend
from forgeml.backends.result import TrainResult
from forgeml.exceptions import BackendError

if TYPE_CHECKING:
    from forgeml.backends.callbacks import TrainingCallback
    from forgeml.config.models import ForgeConfig

logger = logging.getLogger(__name__)


class AxolotlBackend(LLMBackend):
    """Axolotl training backend.

    Translates ForgeConfig into Axolotl's YAML config format and invokes
    axolotl's training API. Supports DeepSpeed, FSDP, and multi-GPU natively.
    """

    @property
    def name(self) -> str:
        return "axolotl"

    @property
    def supported_tasks(self) -> list[str]:
        return [
            "text/chat", "text/instruction", "text/completion",
            "text/code", "text/dpo", "text/ner", "text/summarization",
            "text/translation", "text/qa",
        ]

    def check_requirements(self) -> bool:
        return importlib.util.find_spec("axolotl") is not None

    def train(
        self,
        config: ForgeConfig,
        dataset: Any,
        callbacks: list[TrainingCallback] | None = None,
        log_file: str | None = None,
        quiet: bool = False,
        run_id: str | None = None,
        baseline: bool = False,
    ) -> TrainResult:
        """Translate ForgeConfig -> Axolotl config dict, invoke axolotl.train()."""
        callbacks = callbacks or []
        run_id = run_id or uuid.uuid4().hex[:8]
        start_time = time.time()

        try:
            import axolotl
        except ImportError as exc:
            raise BackendError(
                f"Missing required package: {exc}. "
                f"Install with: pip install 'forgeml[axolotl]'"
            ) from exc

        output_dir = Path(config.output.dir) / run_id
        output_dir.mkdir(parents=True, exist_ok=True)

        # Build Axolotl config dict from ForgeConfig
        axolotl_cfg = self._translate_config(config, output_dir, dataset)

        # Write temporary Axolotl config YAML
        import tempfile
        import yaml as _yaml
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yml", delete=False, dir=str(output_dir)
        ) as tmp:
            _yaml.safe_dump(axolotl_cfg, tmp)
            axolotl_config_path = tmp.name

        # Invoke Axolotl training
        # ... (uses axolotl Python API or subprocess) ...

        duration = time.time() - start_time
        model_save_path = str(output_dir / "final")

        return TrainResult(
            model_path=model_save_path,
            metrics={},
            run_id=run_id,
            artifacts=[str(output_dir)],
            duration_seconds=duration,
        )

    def _translate_config(
        self, config: ForgeConfig, output_dir: Path, dataset: Any
    ) -> dict[str, Any]:
        """Translate ForgeConfig fields into Axolotl's config format."""
        return {
            "base_model": config.model.name,
            "output_dir": str(output_dir),
            "num_epochs": config.training.epochs,
            "micro_batch_size": config.training.batch_size,
            "gradient_accumulation_steps": config.training.gradient_accumulation_steps,
            "learning_rate": config.training.learning_rate,
            "sequence_len": config.training.max_seq_length,
            "lora_r": config.lora.rank if config.lora.enabled else None,
            "lora_alpha": config.lora.alpha if config.lora.enabled else None,
            # ...additional Axolotl-specific config...
        }

    def merge_lora(self, model_path: str, output_path: str) -> str:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        base_model = AutoModelForCausalLM.from_pretrained(model_path)
        model = PeftModel.from_pretrained(base_model, model_path)
        merged = model.merge_and_unload()

        out = Path(output_path)
        out.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(out))
        AutoTokenizer.from_pretrained(model_path).save_pretrained(str(out))
        return str(out)

    def get_tokenizer(self, config: ForgeConfig) -> Any:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(config.model.name)

    def estimate_resources(self, config: ForgeConfig) -> dict[str, Any]:
        vram_mb = estimate_llm_vram_mb(
            model_name=config.model.name,
            quantization=config.model.quantization,
            batch_size=config.training.batch_size,
            max_seq_length=config.training.max_seq_length,
        )
        return {"vram_mb": vram_mb, "disk_mb": 10240, "estimated_time_minutes": 0}

register_backend("axolotl", AxolotlBackend)
```

**Key design decision:** Each new LLM backend translates `ForgeConfig` into its native config format internally. Users write one ForgeML YAML, and the backend adapter handles translation. This is consistent with how existing backends work (TRL, Unsloth).

#### torchtune Backend

```python
# src/forgeml/backends/torchtune.py
class TorchtuneBackend(LLMBackend):
    @property
    def name(self) -> str:
        return "torchtune"

    @property
    def supported_tasks(self) -> list[str]:
        return [
            "text/chat", "text/instruction", "text/completion",
            "text/dpo", "text/ner", "text/summarization",
            "text/translation", "text/qa",
        ]

    def check_requirements(self) -> bool:
        return importlib.util.find_spec("torchtune") is not None

    def train(self, config: ForgeConfig, dataset: Any, ...) -> TrainResult:
        # torchtune uses recipe-based configs. We translate ForgeConfig
        # to a torchtune recipe config and invoke via Python API.
        # torchtune.recipes.full_finetune / lora_finetune
        ...

register_backend("torchtune", TorchtuneBackend)
```

**Key design decision:** torchtune is PyTorch-native and uses "recipes" (Python scripts). We call the recipe functions directly rather than shelling out. torchtune has strong Llama/Mistral support -- the backend detects model architecture from `config.json` and selects the right recipe.

#### LLaMA-Factory Backend

```python
# src/forgeml/backends/llama_factory.py
class LlamaFactoryBackend(LLMBackend):
    @property
    def name(self) -> str:
        return "llama-factory"

    @property
    def supported_tasks(self) -> list[str]:
        return [
            "text/chat", "text/instruction", "text/completion",
            "text/dpo", "text/rlhf", "text/kto", "text/orpo",
        ]

    def check_requirements(self) -> bool:
        return importlib.util.find_spec("llamafactory") is not None

    def train(self, config: ForgeConfig, dataset: Any, ...) -> TrainResult:
        # LLaMA-Factory uses its own dataset registry. We register
        # the ForgeML dataset config and invoke training via Python API.
        ...

register_backend("llama-factory", LlamaFactoryBackend)
```

**Key design decision:** LLaMA-Factory has a WebUI; we only use the Python API layer. LLaMA-Factory supports 100+ models natively with broad task/method coverage (SFT, DPO, PPO, KTO, ORPO).

### 2.2 Audio Backends: SpeechBrain, AudioCraft

Both extend `AudioBackend`.

#### SpeechBrain Backend

```python
# src/forgeml/backends/speechbrain_backend.py
class SpeechBrainBackend(AudioBackend):
    @property
    def name(self) -> str:
        return "speechbrain"

    @property
    def supported_tasks(self) -> list[str]:
        return [
            "audio/asr", "audio/classification",
            "audio/tts", "audio/speaker_id", "audio/enhancement",
        ]

    def check_requirements(self) -> bool:
        return importlib.util.find_spec("speechbrain") is not None

    def train(self, config: ForgeConfig, dataset: Any, ...) -> TrainResult:
        # SpeechBrain uses "recipes" with HyperPyYAML configs.
        # We translate ForgeConfig to SpeechBrain's format.
        ...

    def transcribe(self, model_path: str, audio_path: str) -> str:
        # SpeechBrain ASR inference via EncoderASR or similar
        ...

    def synthesize(self, model_path: str, text: str, output_path: str) -> str:
        # SpeechBrain TTS inference via Tacotron2/FastSpeech2
        ...

register_backend("speechbrain", SpeechBrainBackend)
```

**Key design decision:** SpeechBrain introduces new task subtypes (`audio/tts`, `audio/speaker_id`, `audio/enhancement`). The `AudioBackend` ABC already has optional `transcribe()` and `synthesize()` methods that raise `NotImplementedError` by default, so SpeechBrain overrides them naturally.

#### AudioCraft Backend

```python
# src/forgeml/backends/audiocraft_backend.py
class AudioCraftBackend(AudioBackend):
    @property
    def name(self) -> str:
        return "audiocraft"

    @property
    def supported_tasks(self) -> list[str]:
        return ["audio/generation"]

    def check_requirements(self) -> bool:
        return importlib.util.find_spec("audiocraft") is not None

    def train(self, config: ForgeConfig, dataset: Any, ...) -> TrainResult:
        # AudioCraft fine-tuning for MusicGen / AudioGen / EnCodec
        ...

register_backend("audiocraft", AudioCraftBackend)
```

**Key design decision:** AudioCraft introduces `audio/generation` subtask for music/sound generation. Training is resource-intensive; the backend provides realistic VRAM estimation.

### 2.3 Multimodal Backends: InternVL, Qwen-VL, Florence

All three extend `MultimodalBackend`, following the same pattern as the existing `LLaVABackend`.

```python
# src/forgeml/backends/internvl.py
class InternVLBackend(MultimodalBackend):
    @property
    def name(self) -> str:
        return "internvl"

    @property
    def supported_tasks(self) -> list[str]:
        return ["multimodal/vlm"]

    def check_requirements(self) -> bool:
        return all(
            importlib.util.find_spec(pkg) is not None
            for pkg in ("torch", "transformers", "peft", "PIL")
        )

    def train(self, config, dataset, ...) -> TrainResult:
        # InternVL training via HF Transformers + PEFT LoRA
        # Uses AutoModel with InternVL-specific processor
        ...

    def infer(self, model_path, inputs) -> Any:
        # InternVL inference with image+text
        ...

register_backend("internvl", InternVLBackend)
```

```python
# src/forgeml/backends/qwen_vl.py
class QwenVLBackend(MultimodalBackend):
    @property
    def name(self) -> str:
        return "qwen-vl"

    @property
    def supported_tasks(self) -> list[str]:
        return ["multimodal/vlm"]

    # Same pattern as InternVL
    ...

register_backend("qwen-vl", QwenVLBackend)
```

```python
# src/forgeml/backends/florence.py
class FlorenceBackend(MultimodalBackend):
    @property
    def name(self) -> str:
        return "florence"

    @property
    def supported_tasks(self) -> list[str]:
        return ["multimodal/vlm", "multimodal/grounding"]

    # Florence-2 supports visual grounding / object localization
    ...

register_backend("florence", FlorenceBackend)
```

**Key design decision:** Florence introduces `multimodal/grounding` (visual grounding / object localization with text queries). InternVL and Qwen-VL follow the same HF Transformers + PEFT pattern as LLaVA. All share the existing `MultimodalConfig` (image_size, max_image_tokens, freeze_vision_tower).

### 2.4 Backend Registry Updates

```python
# In src/forgeml/backends/registry.py -- additions

_BACKEND_EXTRA_MAP.update({
    "axolotl": "axolotl",
    "torchtune": "torchtune",
    "llama-factory": "llama-factory",
    "speechbrain": "speechbrain",
    "audiocraft": "audiocraft",
    "internvl": "multimodal",
    "qwen-vl": "multimodal",
    "florence": "multimodal",
})

_MODALITY_PRIORITY.update({
    "text": [
        "unsloth", "trl", "trl-dpo", "trl-ppo", "trl-kto", "trl-orpo",
        "sentence-transformers",
        "axolotl", "torchtune", "llama-factory",  # NEW
    ],
    "audio": [
        "whisper", "audio-classification",
        "speechbrain", "audiocraft",  # NEW
    ],
    "multimodal": [
        "llava",
        "internvl", "qwen-vl", "florence",  # NEW
    ],
})
```

---

## 3. New Text Task Types

### 3.1 NER (Named Entity Recognition)

```python
# In src/forgeml/tasks/text.py -- add:
register_task(
    TaskInfo(
        task_type=TaskType(modality=Modality.TEXT, subtask="ner"),
        description="Named Entity Recognition with token-level labels.",
        default_backend="trl",
        supported_formats=("conll", "ner_json"),
    )
)
```

**Data format -- `conll`:**
```
# Required columns: tokens (list[str]), ner_tags (list[int])
{"tokens": ["John", "lives", "in", "NYC"], "ner_tags": [1, 0, 0, 3]}
```

**Data format -- `ner_json`:**
```json
{"text": "John lives in NYC", "entities": [{"start": 0, "end": 4, "label": "PER"}, ...]}
```

**Backend integration:** NER can be trained via two approaches:
- **Token classification** (`training.method: "token_classification"`) -- uses `AutoModelForTokenClassification` with a classification head. New backend class `TokenClassificationBackend(LLMBackend)` in a new file.
- **Generative extraction** (`training.method: "generative"`, default) -- formats NER as instruction-following via existing SFT backends (TRL, Unsloth, Axolotl). The data processor converts entity annotations to instruction format: `"Extract named entities from: {text}"` -> `"PER: John, LOC: NYC"`.

### 3.2 Summarization

```python
register_task(
    TaskInfo(
        task_type=TaskType(modality=Modality.TEXT, subtask="summarization"),
        description="Text summarization fine-tuning.",
        default_backend="trl",
        supported_formats=("summarization",),
    )
)
```

**Data format -- `summarization`:**
```json
{"document": "The full article text...", "summary": "A concise summary..."}
```

**Backend integration:** Maps directly to SFT with prompt formatting in data processors:
```
Summarize the following text:\n{document}\n\nSummary:\n{summary}
```

No new backend class needed -- existing TRL/Unsloth/Axolotl backends work.

### 3.3 Translation

```python
register_task(
    TaskInfo(
        task_type=TaskType(modality=Modality.TEXT, subtask="translation"),
        description="Machine translation fine-tuning.",
        default_backend="trl",
        supported_formats=("translation",),
    )
)
```

**Data format -- `translation`:**
```json
{"source": "Hello world", "target": "Bonjour le monde", "source_lang": "en", "target_lang": "fr"}
```

**Backend integration:** Maps to SFT with translation prompt template. Also supports seq2seq models (MarianMT, mBART, NLLB) via Seq2SeqTrainer when model architecture requires it.

### 3.4 Question Answering

```python
register_task(
    TaskInfo(
        task_type=TaskType(modality=Modality.TEXT, subtask="qa"),
        description="Question answering fine-tuning (extractive or generative).",
        default_backend="trl",
        supported_formats=("squad", "qa_json"),
    )
)
```

**Data format -- `squad`:**
```json
{"context": "...", "question": "...", "answers": {"text": ["answer"], "answer_start": [42]}}
```

**Data format -- `qa_json`:**
```json
{"context": "...", "question": "...", "answer": "..."}
```

**Backend integration:** Two training methods:
- `training.method: "extractive"` -- `AutoModelForQuestionAnswering` with span extraction
- `training.method: "generative"` (default) -- instruction SFT with context+question -> answer

### 3.5 Data Format Registry Updates

```python
# In src/forgeml/data/formats.py -- additions:
class DataFormat(str, enum.Enum):
    # ...existing...
    CONLL = "conll"
    NER_JSON = "ner_json"
    SUMMARIZATION = "summarization"
    TRANSLATION = "translation"
    SQUAD = "squad"
    QA_JSON = "qa_json"

# Column mappings:
_COLUMN_MAPPINGS[DataFormat.CONLL] = ["tokens", "ner_tags"]
_COLUMN_MAPPINGS[DataFormat.NER_JSON] = ["text", "entities"]
_COLUMN_MAPPINGS[DataFormat.SUMMARIZATION] = ["document", "summary"]
_COLUMN_MAPPINGS[DataFormat.TRANSLATION] = ["source", "target"]
_COLUMN_MAPPINGS[DataFormat.SQUAD] = ["context", "question", "answers"]
_COLUMN_MAPPINGS[DataFormat.QA_JSON] = ["context", "question", "answer"]

# Optional columns:
_OPTIONAL_COLUMNS[DataFormat.TRANSLATION] = ["source_lang", "target_lang"]
_OPTIONAL_COLUMNS[DataFormat.SQUAD] = []
```

### 3.6 New Audio & Multimodal Task Registrations

```python
# In src/forgeml/tasks/audio.py -- additions:
register_task(TaskInfo(
    task_type=TaskType(modality=Modality.AUDIO, subtask="tts"),
    description="Text-to-speech synthesis fine-tuning.",
    default_backend="speechbrain",
    supported_formats=("audio_folder", "ljspeech"),
))
register_task(TaskInfo(
    task_type=TaskType(modality=Modality.AUDIO, subtask="speaker_id"),
    description="Speaker identification and verification.",
    default_backend="speechbrain",
    supported_formats=("audio_folder", "voxceleb"),
))
register_task(TaskInfo(
    task_type=TaskType(modality=Modality.AUDIO, subtask="enhancement"),
    description="Audio enhancement / denoising training.",
    default_backend="speechbrain",
    supported_formats=("audio_folder",),
))
register_task(TaskInfo(
    task_type=TaskType(modality=Modality.AUDIO, subtask="generation"),
    description="Audio/music generation fine-tuning.",
    default_backend="audiocraft",
    supported_formats=("audio_folder",),
))
```

```python
# In src/forgeml/tasks/multimodal.py -- addition:
register_task(TaskInfo(
    task_type=TaskType(modality=Modality.MULTIMODAL, subtask="grounding"),
    description="Visual grounding / object localization with text queries.",
    default_backend="florence",
    supported_formats=("grounding_json",),
))
```

---

## 4. Config Model Extensions

### 4.1 New Pydantic Config Models

```python
# In src/forgeml/config/models.py -- additions:

class DistributedConfig(BaseModel):
    """Distributed training configuration for multi-GPU."""
    model_config = ConfigDict(extra="forbid")

    strategy: str = "auto"  # "auto", "ddp", "fsdp", "deepspeed"
    num_gpus: int | None = None
    deepspeed_config: str | None = None  # path to DS config JSON
    fsdp_config: dict[str, Any] | None = None

    @field_validator("strategy")
    @classmethod
    def validate_strategy(cls, v: str) -> str:
        valid = ("auto", "ddp", "fsdp", "deepspeed")
        if v not in valid:
            raise ValueError(f"strategy must be one of {valid}, got '{v}'.")
        return v


class ServingConfig(BaseModel):
    """Model serving configuration."""
    model_config = ConfigDict(extra="forbid")

    backend: str = "llamacpp"  # "llamacpp", "vllm", "triton", "gradio"
    port: int = 8080
    host: str = "0.0.0.0"
    workers: int = 1
    max_batch_size: int = 32
    timeout: int = 300

    @field_validator("backend")
    @classmethod
    def validate_serving_backend(cls, v: str) -> str:
        valid = ("llamacpp", "vllm", "triton", "gradio")
        if v not in valid:
            raise ValueError(f"serving backend must be one of {valid}, got '{v}'.")
        return v


class DockerConfig(BaseModel):
    """Docker packaging configuration."""
    model_config = ConfigDict(extra="forbid")

    base_image: str = "python:3.11-slim"
    gpu: bool = False
    include_model: bool = True
    port: int = 8080
    extra_packages: list[str] = Field(default_factory=list)
```

### 4.2 ForgeConfig Updates

```python
class ForgeConfig(BaseModel):
    # ...all existing fields unchanged...
    distributed: DistributedConfig | None = None   # NEW
    serving: ServingConfig | None = None            # NEW
    docker: DockerConfig | None = None              # NEW
```

### 4.3 Backward Compatibility

All new config sections are `Optional[...] = None`, so existing YAML configs work without modification. `ConfigDict(extra="forbid")` on `ForgeConfig` continues to reject unknown keys, but since new keys are optional this is safe.

### 4.4 ExportConfig Update

```python
class ExportConfig(BaseModel):
    format: str = "onnx"  # Now also supports: "coreml", "tflite"
    opset_version: int = 17
    quantize: bool = False
    compute_precision: str = "float16"  # CoreML-specific

    @field_validator("format")
    @classmethod
    def validate_format(cls, v: str) -> str:
        valid = ("onnx", "coreml", "tflite")
        if v not in valid:
            raise ValueError(f"export format must be one of {valid}, got '{v}'.")
        return v
```

---

## 5. Export: CoreML + TFLite

### 5.1 CoreML Exporter

```python
# src/forgeml/export/coreml.py
from __future__ import annotations

import logging
from pathlib import Path

from forgeml.exceptions import ExportError
from forgeml.export.base import BaseExporter

logger = logging.getLogger(__name__)


class CoreMLExporter(BaseExporter):
    """Export models to Apple CoreML format using coremltools."""

    @property
    def name(self) -> str:
        return "coreml"

    def export(
        self,
        model_path: str | Path,
        output_path: str | Path,
        compute_precision: str = "float16",
        **kwargs: object,
    ) -> Path:
        try:
            import coremltools as ct
            import torch
        except ImportError as exc:
            raise ExportError(
                f"Missing required package: {exc}. "
                f"Install with: pip install 'forgeml[coreml]'"
            ) from exc

        model_path = Path(model_path).resolve()
        output_path = Path(output_path).resolve()

        if not self.validate(model_path):
            raise ExportError(
                f"Cannot export model at '{model_path}'. "
                "Ensure it is a valid model directory."
            )

        try:
            from transformers import AutoModel, AutoConfig

            auto_config = AutoConfig.from_pretrained(str(model_path))
            model = AutoModel.from_pretrained(str(model_path))
            model.eval()

            # Determine input shape from model config
            # ... (architecture-specific trace logic)

            traced = torch.jit.trace(model, dummy_input)
            precision = ct.precision.FLOAT16 if compute_precision == "float16" else ct.precision.FLOAT32
            mlmodel = ct.convert(
                traced,
                inputs=[ct.TensorType(shape=input_shape)],
                compute_precision=precision,
            )

            output_path.parent.mkdir(parents=True, exist_ok=True)
            mlmodel.save(str(output_path))
            logger.info("CoreML model exported to: %s", output_path)
            return output_path

        except ExportError:
            raise
        except Exception as exc:
            raise ExportError(f"CoreML export failed: {exc}") from exc

    def validate(self, model_path: str | Path) -> bool:
        model_path = Path(model_path)
        if not model_path.exists():
            return False
        if model_path.is_dir():
            return any(
                (model_path / f).exists()
                for f in ("config.json", "model.safetensors", "pytorch_model.bin")
            )
        return model_path.suffix in (".mlmodel", ".mlpackage")
```

**Supported model types:**
- Text classification, NER, QA (encoder models)
- Vision classification (HF and Ultralytics)
- Classical ML models (via sklearn -> ONNX -> CoreML pipeline)

### 5.2 TFLite Exporter

```python
# src/forgeml/export/tflite.py
class TFLiteExporter(BaseExporter):
    """Export models to TensorFlow Lite format."""

    @property
    def name(self) -> str:
        return "tflite"

    def export(
        self,
        model_path: str | Path,
        output_path: str | Path,
        quantize: bool = False,
        **kwargs: object,
    ) -> Path:
        # Strategy: HF model -> ONNX -> TFLite via onnx-tf + TFLite converter
        # OR: HF model -> TF SavedModel via optimum -> TFLite
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise ExportError(
                f"Missing required package: {exc}. "
                f"Install with: pip install 'forgeml[tflite]'"
            ) from exc

        # Export via optimum if available, fallback to ONNX -> TF pipeline
        ...

        if quantize:
            self._quantize_tflite(output_path)

        return Path(output_path)

    def _quantize_tflite(self, model_path: Path) -> None:
        import tensorflow as tf
        converter = tf.lite.TFLiteConverter.from_saved_model(str(model_path))
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()
        quantized_path = model_path.parent / "model_quantized.tflite"
        quantized_path.write_bytes(tflite_model)
```

### 5.3 CLI Integration

```python
# In src/forgeml/cli/convert.py -- add new commands:
@convert_app.command("coreml")
def convert_coreml(
    model: str = typer.Option(..., "--model", "-m"),
    output: str = typer.Option("./coreml-output", "--output", "-o"),
    precision: str = typer.Option("float16", "--precision"),
) -> None:
    """Convert a model to Apple CoreML format."""
    from forgeml.export.coreml import CoreMLExporter
    exporter = CoreMLExporter()
    result = exporter.export(model, output, compute_precision=precision)
    success(f"CoreML model exported to: {result}")

@convert_app.command("tflite")
def convert_tflite(
    model: str = typer.Option(..., "--model", "-m"),
    output: str = typer.Option("./tflite-output", "--output", "-o"),
    quantize: bool = typer.Option(False, "--quantize"),
) -> None:
    """Convert a model to TensorFlow Lite format."""
    from forgeml.export.tflite import TFLiteExporter
    exporter = TFLiteExporter()
    result = exporter.export(model, output, quantize=quantize)
    success(f"TFLite model exported to: {result}")
```

---

## 6. Serving: vLLM, Triton, Gradio

### 6.1 Serving Base Class

Introduce a new `BaseServingBackend` ABC in a new `serving/` package, parallel to the training backend hierarchy:

```python
# src/forgeml/serving/base.py
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseServingBackend(ABC):
    """Abstract base class for serving backends."""

    def __init__(self) -> None:
        self._port: int = 8080
        self._process: Any = None

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the serving backend name."""

    @abstractmethod
    def start(self, model_path: str, *, port: int = 8080, **kwargs: Any) -> None:
        """Start the serving process."""

    @abstractmethod
    def stop(self) -> None:
        """Stop the serving process."""

    @abstractmethod
    def health_check(self) -> bool:
        """Check if the server is healthy."""

    @property
    @abstractmethod
    def is_running(self) -> bool:
        """Return whether the server process is running."""

    @property
    def base_url(self) -> str:
        return f"http://localhost:{self._port}"

    def wait_until_ready(self, timeout: float = 60.0) -> None:
        """Wait until the server is ready to accept requests."""
        import time
        start = time.time()
        while time.time() - start < timeout:
            if self.health_check():
                return
            time.sleep(1.0)
        raise TimeoutError(
            f"Server did not become ready within {timeout}s"
        )
```

### 6.2 vLLM Backend

```python
# src/forgeml/serving/vllm_server.py
class VLLMServer(BaseServingBackend):
    """vLLM serving backend for high-throughput LLM inference.

    Provides OpenAI-compatible API with PagedAttention, continuous batching,
    and tensor parallelism.
    """

    @property
    def name(self) -> str:
        return "vllm"

    def start(
        self,
        model_path: str,
        *,
        port: int = 8000,
        tensor_parallel: int = 1,
        max_model_len: int | None = None,
        quantization: str | None = None,
        **kwargs: Any,
    ) -> None:
        import subprocess
        import sys

        self._port = port
        cmd = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", model_path,
            "--port", str(port),
            "--tensor-parallel-size", str(tensor_parallel),
        ]
        if max_model_len:
            cmd.extend(["--max-model-len", str(max_model_len)])
        if quantization:
            cmd.extend(["--quantization", quantization])

        self._process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def stop(self) -> None:
        if self._process:
            self._process.terminate()
            self._process.wait(timeout=10)
            self._process = None

    def health_check(self) -> bool:
        import httpx
        try:
            resp = httpx.get(f"{self.base_url}/health", timeout=5.0)
            return resp.status_code == 200
        except Exception:
            return False

    @property
    def is_running(self) -> bool:
        return self._process is not None and self._process.poll() is None
```

### 6.3 Triton Inference Server

```python
# src/forgeml/serving/triton_server.py
class TritonServer(BaseServingBackend):
    """NVIDIA Triton Inference Server backend.

    Generates model repository structure and config.pbtxt,
    then launches tritonserver via Docker or local binary.
    """

    @property
    def name(self) -> str:
        return "triton"

    def generate_model_repository(
        self, model_path: str, output_dir: str, model_format: str = "onnx"
    ) -> str:
        """Generate Triton model repository layout:

        model_repository/
          model_name/
            config.pbtxt
            1/
              model.onnx
        """
        repo_dir = Path(output_dir) / "model_repository" / "model"
        version_dir = repo_dir / "1"
        version_dir.mkdir(parents=True, exist_ok=True)

        # Copy model file
        import shutil
        shutil.copy2(model_path, str(version_dir / "model.onnx"))

        # Generate config.pbtxt
        config = self._generate_config_pbtxt(model_format)
        (repo_dir / "config.pbtxt").write_text(config, encoding="utf-8")

        return str(repo_dir.parent)

    def start(self, model_path: str, *, port: int = 8000, **kwargs: Any) -> None:
        # Launch tritonserver via Docker
        docker_mode = kwargs.get("docker", True)
        if docker_mode:
            self._start_docker(model_path, port)
        else:
            self._start_local(model_path, port)
        ...
```

### 6.4 Gradio Demo UI

```python
# src/forgeml/serving/gradio_app.py
class GradioApp:
    """Auto-generate a Gradio demo UI for any trained model."""

    def create_app(self, model_path: str, task_type: str) -> Any:
        import gradio as gr

        if task_type.startswith("text/"):
            return self._create_text_app(model_path, task_type)
        elif task_type.startswith("vision/"):
            return self._create_vision_app(model_path, task_type)
        elif task_type.startswith("audio/"):
            return self._create_audio_app(model_path, task_type)
        elif task_type.startswith("multimodal/"):
            return self._create_multimodal_app(model_path)
        elif task_type.startswith("tabular/"):
            return self._create_tabular_app(model_path)
        else:
            raise ValueError(f"Unsupported task type for Gradio demo: {task_type}")

    def _create_text_app(self, model_path: str, task_type: str) -> Any:
        import gradio as gr
        if task_type == "text/chat":
            # Chat interface
            return gr.ChatInterface(fn=self._chat_fn(model_path))
        else:
            # Text input/output for NER, summarization, translation, QA
            return gr.Interface(
                fn=self._text_fn(model_path, task_type),
                inputs=gr.Textbox(label="Input"),
                outputs=gr.Textbox(label="Output"),
            )

    def _create_vision_app(self, model_path: str, task_type: str) -> Any:
        import gradio as gr
        return gr.Interface(
            fn=self._vision_fn(model_path, task_type),
            inputs=gr.Image(type="filepath"),
            outputs=gr.Label(num_top_classes=5),
        )

    def launch(self, model_path: str, task_type: str, port: int = 7860, share: bool = False) -> None:
        app = self.create_app(model_path, task_type)
        app.launch(server_port=port, share=share)
```

### 6.5 Serving CLI Integration

```python
# In src/forgeml/cli/serve.py -- add new commands:

@serve_app.command("vllm")
def serve_vllm(
    model: str = typer.Option(..., "--model", "-m"),
    port: int = typer.Option(8000, "--port", "-p"),
    tensor_parallel: int = typer.Option(1, "--tp"),
    max_model_len: int | None = typer.Option(None, "--max-model-len"),
    quantization: str | None = typer.Option(None, "--quantization"),
) -> None:
    """Serve a model with vLLM (high-throughput, OpenAI-compatible)."""
    from forgeml.serving.vllm_server import VLLMServer
    server = VLLMServer()
    server.start(model, port=port, tensor_parallel=tensor_parallel, ...)
    server.wait_until_ready()
    # ... (same pattern as existing serve_llamacpp) ...

@serve_app.command("triton")
def serve_triton(
    model: str = typer.Option(..., "--model", "-m"),
    port: int = typer.Option(8000, "--port", "-p"),
    model_format: str = typer.Option("onnx", "--format"),
    docker: bool = typer.Option(True, "--docker/--no-docker"),
) -> None:
    """Serve a model with NVIDIA Triton Inference Server."""
    ...

@serve_app.command("demo")
def serve_demo(
    model: str = typer.Option(..., "--model", "-m"),
    task: str = typer.Option(..., "--task", "-t"),
    port: int = typer.Option(7860, "--port", "-p"),
    share: bool = typer.Option(False, "--share"),
) -> None:
    """Launch a Gradio demo UI for a trained model."""
    from forgeml.serving.gradio_app import GradioApp
    app = GradioApp()
    app.launch(model, task, port=port, share=share)
```

---

## 7. Plugin System

### 7.1 Discovery Mechanism

Use Python entry points (the standard `importlib.metadata` approach). This is the established Python pattern for extensibility.

**Plugin registration via third-party `pyproject.toml`:**
```toml
# In a community plugin package:
[project.entry-points."forgeml.backends"]
my_backend = "my_package.backend:MyBackend"

[project.entry-points."forgeml.exporters"]
my_exporter = "my_package.exporter:MyExporter"
```

**Plugin discovery in ForgeML:**
```python
# src/forgeml/plugins.py
from __future__ import annotations

import importlib.metadata
import logging

from forgeml.backends.base import BaseBackend
from forgeml.backends.registry import register_backend

logger = logging.getLogger(__name__)


def discover_plugins() -> None:
    """Discover and load community plugins via entry points.

    Looks for entry points in the 'forgeml.backends' and
    'forgeml.exporters' groups. Each entry point should point to a class
    that extends BaseBackend or BaseExporter.
    """
    for ep in importlib.metadata.entry_points(group="forgeml.backends"):
        try:
            cls = ep.load()
            if isinstance(cls, type) and issubclass(cls, BaseBackend):
                instance = cls()
                register_backend(instance.name, cls)
                logger.info("Loaded plugin backend: %s (%s)", instance.name, ep.name)
            else:
                logger.warning(
                    "Plugin %s is not a BaseBackend subclass, skipping", ep.name
                )
        except Exception as exc:
            logger.debug("Failed to load plugin %s: %s", ep.name, exc)
```

**Integration point:** Called at the end of `_discover_backends()`:
```python
# In src/forgeml/backends/registry.py:
def _discover_backends() -> None:
    # ...existing pkgutil discovery...

    # Also discover entry-point plugins
    try:
        from forgeml.plugins import discover_plugins
        discover_plugins()
    except Exception as exc:
        logger.debug("Plugin discovery failed: %s", exc)
```

### 7.2 Plugin Validation

```python
def validate_plugin(cls: type) -> list[str]:
    """Validate that a plugin class meets ForgeML requirements.

    Returns list of validation errors (empty = valid).
    """
    errors: list[str] = []
    if not issubclass(cls, BaseBackend):
        errors.append(f"{cls.__name__} must subclass BaseBackend")
    if getattr(cls, "__abstractmethods__", set()):
        errors.append(
            f"{cls.__name__} has unimplemented abstract methods: "
            f"{cls.__abstractmethods__}"
        )
    try:
        instance = cls()
        if not isinstance(instance.name, str) or not instance.name:
            errors.append("name property must return a non-empty string")
        if not isinstance(instance.supported_tasks, list):
            errors.append("supported_tasks must return a list")
    except Exception as exc:
        errors.append(f"Cannot instantiate: {exc}")
    return errors
```

### 7.3 Plugin CLI

```python
# src/forgeml/cli/plugin.py
plugin_app = typer.Typer(name="plugin", help="Manage ForgeML plugins.")

@plugin_app.command("list")
def list_plugins() -> None:
    """List installed ForgeML plugins."""
    import importlib.metadata
    eps = importlib.metadata.entry_points(group="forgeml.backends")
    # Display table with name, module, status
    ...

@plugin_app.command("info")
def plugin_info(name: str) -> None:
    """Show detailed information about a plugin."""
    ...
```

---

## 8. Model Card Auto-Generation Enhancement

### 8.1 Current State

The existing `generate_model_card()` in `src/forgeml/publishing/model_card.py` accepts a `ForgeConfig`, optional metrics dict, and hardware info. It produces a static template with training details.

### 8.2 Enhancements

```python
def generate_model_card(
    config: ForgeConfig,
    repo_id: str = "",
    metrics: dict[str, Any] | None = None,
    hardware_info: dict[str, Any] | None = None,
    eval_results: list[EvalResult] | None = None,  # NEW
    train_result: TrainResult | None = None,        # NEW
    license_id: str = "apache-2.0",
    auto_detect: bool = True,                       # NEW
) -> str:
    ...
```

**Auto-detection (when `auto_detect=True`):** Reads the output directory for:
- `trainer_state.json` -- actual training hyperparameters and loss history
- `eval_results.json` -- evaluation metrics
- `model_meta.json` -- algorithm, feature names (ML models)
- `config.json` -- model architecture details

**Evaluation section:** If `eval_results` is provided, generate benchmark tables:
```markdown
## Evaluation Results

| Benchmark | Metric | Score |
|-----------|--------|-------|
| arc_challenge | acc | 0.4523 |
| hellaswag | acc_norm | 0.6234 |
```

**Per-modality templates:** Different card layouts for text, vision, audio, tabular, multimodal models.

**Carbon footprint estimation:** From hardware info + duration.

---

## 9. Docker/OCI Packaging

### 9.1 Dockerfile Generation

```python
# src/forgeml/packaging/docker.py
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def generate_dockerfile(
    model_path: str,
    task_type: str,
    serving_backend: str = "llamacpp",
    base_image: str | None = None,
    gpu: bool = False,
    port: int = 8080,
) -> str:
    """Generate a Dockerfile for serving a trained model."""
    if base_image is None:
        if gpu:
            base_image = "nvidia/cuda:12.1.0-runtime-ubuntu22.04"
        else:
            base_image = "python:3.11-slim"

    return f"""\
# Stage 1: Builder
FROM {base_image} AS builder
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Stage 2: Runtime
FROM {base_image}
WORKDIR /app
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY model/ /app/model/
COPY serve.py /app/

EXPOSE {port}
HEALTHCHECK CMD curl -f http://localhost:{port}/health || exit 1
CMD ["python", "/app/serve.py", "--port", "{port}"]
"""


def generate_serve_script(
    task_type: str, serving_backend: str, port: int = 8080
) -> str:
    """Generate a minimal serve.py entry point for the Docker image."""
    ...


def generate_requirements(task_type: str, serving_backend: str) -> str:
    """Generate minimal requirements.txt for the Docker image."""
    base = ["forgeml"]
    if serving_backend == "vllm":
        base.append("vllm")
    elif serving_backend == "gradio":
        base.append("gradio")
    return "\n".join(base) + "\n"
```

### 9.2 CLI Integration

```python
# src/forgeml/cli/package.py
package_app = typer.Typer(name="package", help="Package models for deployment.")

@package_app.command("docker")
def package_docker(
    model: str = typer.Option(..., "--model", "-m"),
    task: str = typer.Option(..., "--task", "-t"),
    serving: str = typer.Option("llamacpp", "--serving"),
    gpu: bool = typer.Option(False, "--gpu"),
    output: str = typer.Option("./docker-output", "--output", "-o"),
    build: bool = typer.Option(False, "--build"),
    tag: str = typer.Option("forgeml-model:latest", "--tag"),
) -> None:
    """Generate Dockerfile and build context for model deployment."""
    ...
```

---

## 10. Interactive TUI Mode

### 10.1 Architecture

The TUI uses [Textual](https://textual.textualize.io/), which builds on Rich (already a project dependency). The TUI provides a full-screen interactive interface as an alternative to the CLI.

**Key principle:** The TUI is a thin UI layer. It reuses all existing library modules (backends, config, data loaders, evaluation). It NEVER duplicates business logic.

```python
# src/forgeml/tui/app.py
from __future__ import annotations

from textual.app import App, ComposeResult
from textual.widgets import Header, Footer


class ForgeMLApp(App):
    """ForgeML interactive TUI application."""

    CSS_PATH = "forge.tcss"
    TITLE = "ForgeML"
    BINDINGS = [
        ("q", "quit", "Quit"),
        ("t", "train", "Train"),
        ("e", "eval", "Evaluate"),
        ("h", "hardware", "Hardware"),
        ("s", "serve", "Serve"),
    ]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield DashboardView()
        yield Footer()

    def action_train(self) -> None:
        self.push_screen(TrainScreen())

    def action_eval(self) -> None:
        self.push_screen(EvalScreen())
```

### 10.2 Screen Architecture

```
ForgeMLApp
  +-- DashboardView (hardware info, recent runs)
  +-- TrainScreen (config selection, backend selection, launch training)
  |     +-- ConfigEditor (YAML editor with live Pydantic validation)
  |     +-- TrainProgress (real-time loss display, metrics table)
  +-- EvalScreen (model evaluation dashboard)
  +-- HardwareScreen (GPU/CPU utilization, live update)
  +-- ServeScreen (serving configuration, health monitoring)
```

### 10.3 Training Integration

```python
# The TUI calls the same backend code as the CLI:
async def on_train_start(self) -> None:
    from forgeml.backends.registry import get_for_task
    from forgeml.config.loader import load_config
    from forgeml.data.loader import load_training_data

    config = load_config(self.config_path)
    backend = get_for_task(config.task.type)
    dataset = load_training_data(config.dataset)

    # Run training in a worker thread to keep TUI responsive
    result = await self.run_in_thread(
        backend.train, config, dataset, callbacks=[self.tui_callback]
    )
    self.update_results(result)
```

### 10.4 TUI Training Callback

```python
# src/forgeml/tui/callback.py
from forgeml.backends.callbacks import DefaultTrainingCallback


class TUITrainingCallback(DefaultTrainingCallback):
    """Training callback that updates the TUI in real-time."""

    def __init__(self, app: ForgeMLApp) -> None:
        self.app = app

    def on_step(self, step: int, loss: float, **kwargs: Any) -> None:
        self.app.call_from_thread(self.app.update_progress, step, loss)

    def on_epoch_end(self, epoch: int, metrics: dict[str, float], **kwargs: Any) -> None:
        self.app.call_from_thread(self.app.update_metrics, epoch, metrics)

    def on_save(self, path: str, **kwargs: Any) -> None:
        self.app.call_from_thread(self.app.notify_save, path)
```

### 10.5 CLI Entry Point

```python
# In src/forgeml/cli/app.py -- add:
@app.command("ui")
def launch_tui() -> None:
    """Launch the interactive ForgeML TUI."""
    from forgeml.tui.app import ForgeMLApp
    tui_app = ForgeMLApp()
    tui_app.run()
```

---

## 11. Lazy Import Strategy

### 11.1 New Libraries Requiring Lazy Loading

All of these MUST be lazy-imported (inside method bodies, never at module level):

| Library | Where Used | Import Location |
|---------|-----------|-----------------|
| `axolotl` | AxolotlBackend.train() | Inside train() method |
| `torchtune` | TorchtuneBackend.train() | Inside train() method |
| `llamafactory` | LlamaFactoryBackend.train() | Inside train() method |
| `speechbrain` | SpeechBrainBackend.train() | Inside train() method |
| `audiocraft` | AudioCraftBackend.train() | Inside train() method |
| `coremltools` | CoreMLExporter.export() | Inside export() method |
| `tensorflow` | TFLiteExporter.export() | Inside export() method |
| `vllm` | VLLMServer.start() | Inside start() method |
| `gradio` | GradioApp.create_app() | Inside create_app() method |
| `textual` | ForgeMLApp | Only in tui/ package |
| `docker` | DockerPackager | Inside build methods |

### 11.2 Import Guard Pattern

Continue the established pattern from all existing backends:

```python
def check_requirements(self) -> bool:
    return importlib.util.find_spec("axolotl") is not None

def train(self, config, dataset, ...) -> TrainResult:
    try:
        import axolotl
    except ImportError as exc:
        raise BackendError(
            f"Missing required package: {exc}. "
            f"Install with: pip install 'forgeml[axolotl]'"
        ) from exc
    # ... use axolotl ...
```

### 11.3 TYPE_CHECKING Guard

For type annotations referencing heavy libraries:

```python
from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedModel
```

This pattern is already used throughout the codebase (e.g., `backends/base.py` uses `TYPE_CHECKING` for `ForgeConfig`, `TrainingCallback`).

---

## 12. Dependency Groups

### 12.1 New pyproject.toml Optional Dependencies

```toml
[project.optional-dependencies]
# ...all existing groups unchanged...

# Phase 4: New training backends
axolotl = [
    "axolotl>=0.4",
    "torch>=2.0",
    "transformers>=4.40",
    "datasets>=2.19",
    "accelerate>=0.30",
    "peft>=0.11",
    "deepspeed>=0.14",
]
torchtune = [
    "torchtune>=0.2",
    "torch>=2.2",
    "torchao>=0.1",
]
llama-factory = [
    "llamafactory>=0.8",
    "torch>=2.0",
    "transformers>=4.40",
    "datasets>=2.19",
    "peft>=0.11",
]
speechbrain = [
    "speechbrain>=1.0",
    "torch>=2.0",
    "torchaudio>=2.0",
]
audiocraft = [
    "audiocraft>=1.0",
    "torch>=2.0",
]

# Phase 4: New export formats
coreml = [
    "coremltools>=7.0",
    "torch>=2.0",
]
tflite = [
    "tensorflow>=2.15",
    "optimum>=1.17",
]

# Phase 4: New serving backends
vllm = [
    "vllm>=0.4",
]
triton = [
    "tritonclient[all]>=2.40",
]
gradio = [
    "gradio>=4.0",
]

# Phase 4: TUI
tui = [
    "textual>=0.50",
]

# Phase 4: Docker packaging
docker = [
    "docker>=7.0",
]

# Phase 4: Documentation
docs = [
    "mkdocs-material>=9.5",
    "mkdocstrings[python]>=0.24",
    "mkdocs-gen-files>=0.5",
]

# Meta-groups (updated)
all = [
    "forgeml[torch,trl,monitoring,vision,audio,multimodal,tabular]",
]
full = [
    "forgeml[all,axolotl,torchtune,vllm,gradio,tui,coreml,onnx]",
]
```

---

## 13. Test Architecture

### 13.1 Test Structure

```
tests/
  unit/
    backends/
      test_axolotl.py
      test_torchtune.py
      test_llama_factory.py
      test_speechbrain.py
      test_audiocraft.py
      test_internvl.py
      test_qwen_vl.py
      test_florence.py
    config/
      test_new_config_models.py      # DistributedConfig, ServingConfig, DockerConfig
      test_task_registry_phase4.py   # NER, summarization, etc.
    data/
      test_ner_formats.py
      test_summarization_format.py
      test_translation_format.py
      test_qa_format.py
    export/
      test_coreml_export.py
      test_tflite_export.py
    serving/
      test_vllm_server.py
      test_triton_server.py
      test_gradio_app.py
    test_plugins.py
    test_docker_packaging.py
  integration/
    test_train_ner.py
    test_train_summarization.py
    test_serve_vllm.py
    test_export_pipeline.py
    test_plugin_loading.py
  tui/
    test_tui_app.py
    test_tui_screens.py
    test_tui_callbacks.py
  fixtures/
    sample_ner_data.jsonl
    sample_summarization_data.jsonl
    sample_translation_data.jsonl
    sample_qa_data.jsonl
    sample_grounding_data.jsonl
```

### 13.2 Mock Strategy for Heavy Dependencies

**Pattern 1: Mock at import boundary**

```python
# tests/unit/backends/test_axolotl.py
import pytest
from unittest.mock import MagicMock, patch


@pytest.fixture
def mock_axolotl():
    """Mock the axolotl library."""
    mock = MagicMock()
    with patch.dict("sys.modules", {"axolotl": mock, "axolotl.train": mock.train}):
        yield mock


def test_axolotl_backend_name():
    from forgeml.backends.axolotl import AxolotlBackend
    backend = AxolotlBackend()
    assert backend.name == "axolotl"


def test_axolotl_supported_tasks():
    from forgeml.backends.axolotl import AxolotlBackend
    backend = AxolotlBackend()
    assert "text/chat" in backend.supported_tasks
    assert "text/ner" in backend.supported_tasks
```

**Pattern 2: check_requirements returns False when deps missing**

```python
def test_axolotl_check_requirements_missing():
    with patch("importlib.util.find_spec", return_value=None):
        from forgeml.backends.axolotl import AxolotlBackend
        backend = AxolotlBackend()
        assert not backend.check_requirements()
```

**Pattern 3: Shared fixtures in conftest.py**

```python
# tests/conftest.py
@pytest.fixture
def sample_text_config():
    from forgeml.config.models import (
        DatasetConfig, ForgeConfig, ModelConfig, TaskConfig, TrainingConfig,
    )
    return ForgeConfig(
        task=TaskConfig(type="text/chat"),
        model=ModelConfig(name="test-model"),
        training=TrainingConfig(epochs=1, batch_size=1),
        dataset=DatasetConfig(path="test.jsonl"),
    )

@pytest.fixture
def sample_ner_config():
    from forgeml.config.models import (
        DatasetConfig, ForgeConfig, ModelConfig, TaskConfig, TrainingConfig,
    )
    return ForgeConfig(
        task=TaskConfig(type="text/ner"),
        model=ModelConfig(name="bert-base-uncased"),
        training=TrainingConfig(epochs=1, batch_size=8),
        dataset=DatasetConfig(path="ner_data.jsonl", format="conll"),
    )
```

### 13.3 Testing Serving Backends

```python
# Unit tests: mock subprocess/httpx
def test_vllm_server_start_command(mock_subprocess):
    server = VLLMServer()
    server.start("test-model", port=8765)
    mock_subprocess.Popen.assert_called_once()
    cmd = mock_subprocess.Popen.call_args[0][0]
    assert "--model" in cmd
    assert "8765" in cmd

# Integration tests: mark with @pytest.mark.integration
@pytest.mark.integration
@pytest.mark.skipif(not shutil.which("vllm"), reason="vLLM not installed")
def test_vllm_server_lifecycle():
    server = VLLMServer()
    server.start("meta-llama/Llama-2-7b-hf", port=8765)
    assert server.health_check()
    server.stop()
    assert not server.is_running
```

### 13.4 Testing the Plugin System

```python
def test_plugin_discovery():
    from unittest.mock import MagicMock, patch
    from forgeml.backends.base import BaseBackend

    class MockBackend(BaseBackend):
        @property
        def name(self): return "mock-plugin"
        @property
        def supported_tasks(self): return ["text/chat"]
        def check_requirements(self): return True
        def train(self, *args, **kwargs): ...

    mock_ep = MagicMock()
    mock_ep.name = "mock-plugin"
    mock_ep.load.return_value = MockBackend

    with patch("importlib.metadata.entry_points", return_value=[mock_ep]):
        from forgeml.plugins import discover_plugins
        discover_plugins()

    from forgeml.backends.registry import _REGISTRY
    assert "mock-plugin" in _REGISTRY
```

### 13.5 Testing the TUI

Use Textual's built-in testing framework:

```python
import pytest
from textual.testing import AppTest


@pytest.mark.tui
async def test_tui_launches():
    from forgeml.tui.app import ForgeMLApp
    async with AppTest.run_test(ForgeMLApp) as pilot:
        assert pilot.app.title == "ForgeML"
        await pilot.press("q")
```

---

## 14. CI/CD Pipeline

### 14.1 GitHub Actions Workflow

```yaml
# .github/workflows/ci.yml
name: CI

on:
  push:
    branches: [main, dev, "feature/**"]
  pull_request:
    branches: [main, dev]

jobs:
  lint:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install ruff mypy pydantic typer rich
      - run: ruff check src/forgeml/
      - run: ruff format --check src/forgeml/
      - run: mypy src/ --ignore-missing-imports

  test-unit:
    runs-on: ${{ matrix.os }}
    strategy:
      matrix:
        os: [ubuntu-latest, windows-latest, macos-latest]
        python-version: ["3.10", "3.11", "3.12"]
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}
      - run: pip install -e ".[dev]"
      - run: pytest tests/unit/ -v --cov=src/forgeml --cov-report=xml
      - uses: codecov/codecov-action@v4
        with:
          file: ./coverage.xml
        if: matrix.os == 'ubuntu-latest' && matrix.python-version == '3.11'

  test-integration:
    runs-on: ubuntu-latest
    needs: test-unit
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install -e ".[dev,torch,trl,tabular]"
      - run: pytest tests/integration/ -v -m "not gpu"

  test-gpu:
    runs-on: [self-hosted, gpu]
    needs: test-unit
    if: github.event_name == 'push' && github.ref == 'refs/heads/main'
    steps:
      - uses: actions/checkout@v4
      - run: pip install -e ".[dev,all]"
      - run: pytest tests/ -v -m "gpu"

  docs:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install -e ".[docs]"
      - run: mkdocs build --strict

  publish:
    runs-on: ubuntu-latest
    needs: [lint, test-unit, test-integration]
    if: startsWith(github.ref, 'refs/tags/v')
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
      - run: pip install build twine
      - run: python -m build
      - run: twine upload dist/*
        env:
          TWINE_USERNAME: __token__
          TWINE_PASSWORD: ${{ secrets.PYPI_API_TOKEN }}
```

### 14.2 Test Markers

```toml
# In pyproject.toml:
[tool.pytest.ini_options]
testpaths = ["tests"]
markers = [
    "gpu: requires GPU hardware",
    "integration: integration tests (may download models)",
    "slow: slow-running tests (>30s)",
    "tui: TUI-specific tests (require textual)",
]
```

### 14.3 Pre-commit Hooks

```yaml
# .pre-commit-config.yaml
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.4.0
    hooks:
      - id: ruff
        args: [--fix]
      - id: ruff-format
  - repo: https://github.com/pre-commit/mirrors-mypy
    rev: v1.10.0
    hooks:
      - id: mypy
        additional_dependencies: [pydantic>=2.0, typer>=0.12]
        args: [--ignore-missing-imports]
```

---

## 15. Documentation Site

### 15.1 MkDocs Material Configuration

```yaml
# mkdocs.yml
site_name: ForgeML
site_description: Universal CLI ML & LLM Training Toolkit
repo_url: https://github.com/forgeml/forgeml

theme:
  name: material
  features:
    - navigation.tabs
    - navigation.sections
    - navigation.expand
    - content.code.copy
    - content.tabs.link
    - search.suggest
  palette:
    - scheme: default
      primary: deep purple
      toggle:
        icon: material/brightness-7
    - scheme: slate
      primary: deep purple
      toggle:
        icon: material/brightness-4

plugins:
  - search
  - mkdocstrings:
      handlers:
        python:
          paths: [src]
          options:
            show_source: true
            show_root_heading: true
  - gen-files:
      scripts:
        - docs/gen_ref_pages.py

nav:
  - Home: index.md
  - Getting Started:
    - Installation: getting-started/installation.md
    - Quick Start: getting-started/quickstart.md
    - Configuration: getting-started/configuration.md
  - Training:
    - Text/LLM: training/text.md
    - Vision: training/vision.md
    - Audio: training/audio.md
    - Multimodal: training/multimodal.md
    - Classical ML: training/ml.md
    - NER: training/ner.md
    - Summarization: training/summarization.md
  - Serving:
    - llama.cpp: serving/llamacpp.md
    - vLLM: serving/vllm.md
    - Triton: serving/triton.md
    - Gradio Demo: serving/gradio.md
  - Export:
    - ONNX: export/onnx.md
    - GGUF: export/gguf.md
    - CoreML: export/coreml.md
    - TFLite: export/tflite.md
  - Evaluation: evaluation.md
  - Pipelines: pipelines.md
  - Plugins:
    - Using Plugins: plugins/using.md
    - Writing Plugins: plugins/writing.md
  - TUI: tui.md
  - API Reference: reference/
  - CLI Reference: cli-reference.md
```

### 15.2 Auto-Generated API Reference

```python
# docs/gen_ref_pages.py
"""Generate API reference pages from source code docstrings."""
from pathlib import Path
import mkdocs_gen_files

nav = mkdocs_gen_files.Nav()

for path in sorted(Path("src/forgeml").rglob("*.py")):
    module_path = path.relative_to("src").with_suffix("")
    doc_path = path.relative_to("src").with_suffix(".md")
    full_doc_path = Path("reference", doc_path)

    parts = tuple(module_path.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
        doc_path = doc_path.with_name("index.md")
        full_doc_path = full_doc_path.with_name("index.md")

    nav[parts] = doc_path.as_posix()

    with mkdocs_gen_files.open(full_doc_path, "w") as fd:
        ident = ".".join(parts)
        fd.write(f"::: {ident}")

    mkdocs_gen_files.set_edit_path(full_doc_path, path)
```

---

## 16. Exception Hierarchy Extensions

```python
# Additions to src/forgeml/exceptions.py:

class ServingError(ForgeError):
    """Serving/inference server error."""
    exit_code: int = 14

class PluginError(ForgeError):
    """Plugin loading or validation error."""
    exit_code: int = 15

class PackagingError(ForgeError):
    """Docker/OCI packaging error."""
    exit_code: int = 16

class TUIError(ForgeError):
    """TUI application error."""
    exit_code: int = 17
```

---

## 17. Migration & Compatibility

### 17.1 No Breaking Changes

Phase 4 is entirely additive:
- All new config fields are `Optional[...] = None`
- All new CLI commands are new sub-commands or new commands
- All new backends use the existing ABC hierarchy with no changes to base classes
- The plugin system discovers entry points passively -- no existing behavior changes
- Existing YAML configs continue to work without modification

### 17.2 Version Bump

Phase 4 warrants a minor version bump: `0.1.0` -> `0.2.0`

### 17.3 Implementation Priority (Suggested Order)

| Priority | Component | Effort | Risk | Rationale |
|----------|-----------|--------|------|-----------|
| 1 | New text tasks (NER, summarization, translation, QA) | Low | Low | Builds on existing SFT infrastructure |
| 2 | Plugin system | Medium | Low | Foundational, enables community |
| 3 | CI/CD pipeline | Medium | Low | Needed before any public release |
| 4 | Axolotl + torchtune backends | Medium | Medium | Highest user value among new backends |
| 5 | CoreML + TFLite export | Medium | Low | Straightforward, extends existing patterns |
| 6 | vLLM + Gradio serving | Medium | Medium | High user value |
| 7 | Documentation site (MkDocs) | Medium | Low | Needed for all the above |
| 8 | Test suite expansion | Ongoing | Low | Continuous throughout implementation |
| 9 | TUI mode | High | Medium | Significant effort but well-scoped |
| 10 | SpeechBrain + AudioCraft | Medium | Medium | Niche but valuable |
| 11 | InternVL + Qwen-VL + Florence | Medium | Low | Follow LLaVA pattern |
| 12 | LLaMA-Factory backend | Medium | Low | Similar to Axolotl |
| 13 | Triton serving | Medium | Medium | Enterprise/production focus |
| 14 | Docker packaging | Low | Low | Deployment convenience |

### 17.4 Complete File Inventory

**New files (24 files):**
```
src/forgeml/
  backends/
    axolotl.py              # Axolotl LLM backend
    torchtune.py            # torchtune LLM backend
    llama_factory.py        # LLaMA-Factory LLM backend
    speechbrain_backend.py  # SpeechBrain audio backend
    audiocraft_backend.py   # AudioCraft audio backend
    internvl.py             # InternVL multimodal backend
    qwen_vl.py              # Qwen-VL multimodal backend
    florence.py             # Florence multimodal backend
  export/
    coreml.py               # CoreML exporter
    tflite.py               # TFLite exporter
  serving/
    __init__.py             # Serving package
    base.py                 # BaseServingBackend ABC
    vllm_server.py          # vLLM server
    triton_server.py        # Triton server
    gradio_app.py           # Gradio demo generator
  packaging/
    __init__.py             # Packaging package
    docker.py               # Dockerfile generation
  tui/
    __init__.py             # TUI package
    app.py                  # Main Textual app
    callback.py             # TUI training callback
    forge.tcss              # Textual CSS styles
  plugins.py                # Plugin discovery via entry points
  cli/
    plugin.py               # Plugin CLI commands
    package.py              # Docker packaging CLI
```

**Modified files (12 files):**
```
src/forgeml/
  backends/registry.py      # New backends in priority/extra maps
  config/models.py          # DistributedConfig, ServingConfig, DockerConfig, ExportConfig update
  tasks/text.py             # NER, summarization, translation, QA registrations
  tasks/audio.py            # TTS, speaker_id, enhancement, generation registrations
  tasks/multimodal.py       # grounding registration
  data/formats.py           # New DataFormat entries + column mappings
  publishing/model_card.py  # Enhanced auto-generation
  exceptions.py             # ServingError, PluginError, PackagingError, TUIError
  cli/app.py                # Wire new sub-apps (plugin, package, ui command)
  cli/serve.py              # Add vllm, triton, demo commands
  cli/convert.py            # Add coreml, tflite commands
pyproject.toml              # New dependency groups
```

**New top-level files:**
```
mkdocs.yml                  # Documentation site config
.github/workflows/ci.yml    # CI/CD pipeline
.pre-commit-config.yaml     # Pre-commit hooks
docs/                       # Documentation content (multiple .md files)
```

---

## Summary

Phase 4 is a clean, additive evolution of the existing architecture. The key design principles:

1. **No new training base classes** -- all new backends fit into existing ABCs (`LLMBackend`, `AudioBackend`, `MultimodalBackend`)
2. **One new serving ABC** -- `BaseServingBackend` in `serving/base.py`, parallel to the training hierarchy
3. **Entry-point plugins** -- the standard Python extension mechanism via `importlib.metadata`, not a custom system
4. **TUI as a thin UI layer** -- reuses all existing library modules, never duplicates business logic
5. **Lazy everything** -- all heavy libraries are lazy-imported inside method bodies
6. **Config is additive** -- all new Pydantic models are optional fields on `ForgeConfig`
7. **Tests mock at the import boundary** -- never require actual GPU or heavy deps for unit tests
8. **Zero breaking changes** -- existing configs, CLI commands, and APIs continue to work unchanged
