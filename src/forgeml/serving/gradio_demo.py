"""Gradio demo generator — auto-generate task-appropriate Gradio interfaces.

Creates a Gradio app based on the model's task type, providing an interactive
web UI for model inference. Supports:
    - text/chat -> gr.ChatInterface
    - vision/classification -> Image upload + label output
    - audio/asr -> Audio upload + transcript output
    - tabular/* -> CSV/dataframe upload + prediction output
    - Fallback -> generic text input/output

Task auto-detection from model metadata (config.json, model_meta.json).

Gradio is lazy-imported.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from forgeml.exceptions import ServingError

logger = logging.getLogger(__name__)

# Task type -> description for UI labeling
_TASK_LABELS: dict[str, str] = {
    "text/chat": "Chat",
    "text/instruction": "Text Generation",
    "text/completion": "Text Completion",
    "text/code": "Code Generation",
    "text/ner": "Named Entity Recognition",
    "text/summarization": "Summarization",
    "text/translation": "Translation",
    "text/qa": "Question Answering",
    "vision/classification": "Image Classification",
    "vision/detection": "Object Detection",
    "vision/generation": "Image Generation",
    "audio/asr": "Speech Recognition",
    "audio/classification": "Audio Classification",
    "multimodal/vlm": "Vision-Language Model",
    "tabular/classification": "Tabular Classification",
    "tabular/regression": "Tabular Regression",
    "tabular/timeseries": "Time Series Forecasting",
}


def detect_task_type(model_path: str | Path) -> str | None:
    """Auto-detect the task type from model metadata files.

    Checks for task type in the following order:
        1. model_meta.json (ForgeML training metadata)
        2. config.json (HuggingFace model config)

    Args:
        model_path: Path to the model directory.

    Returns:
        Task type string (e.g. "text/chat") or None if not detected.
    """
    model_path = Path(model_path)

    # Check ForgeML model metadata first
    meta_path = model_path / "model_meta.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            task = meta.get("task") or meta.get("task_type")
            if task:
                logger.info("Detected task type from model_meta.json: %s", task)
                return str(task)
        except (json.JSONDecodeError, OSError):
            pass

    # Check HuggingFace config.json
    config_path = model_path / "config.json"
    if config_path.exists():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            # HF pipeline_tag or model_type can hint at task type
            pipeline_tag = config.get("pipeline_tag", "")
            model_type = config.get("model_type", "")
            architectures = config.get("architectures", [])

            if pipeline_tag:
                task = _map_pipeline_tag(pipeline_tag)
                if task:
                    logger.info("Detected task type from pipeline_tag: %s", task)
                    return task

            # Infer from architecture names
            arch_str = " ".join(architectures).lower()
            if "forcausallm" in arch_str or "gpt" in model_type:
                return "text/chat"
            if "forsequenceclassification" in arch_str:
                return "text/classification"
            if "forimageclassification" in arch_str:
                return "vision/classification"
            if "whisper" in model_type or "forspeechseq2seq" in arch_str:
                return "audio/asr"
            if "foraudioclassification" in arch_str:
                return "audio/classification"

        except (json.JSONDecodeError, OSError):
            pass

    return None


def _map_pipeline_tag(tag: str) -> str | None:
    """Map HuggingFace pipeline_tag to ForgeML task type."""
    mapping = {
        "text-generation": "text/chat",
        "text2text-generation": "text/instruction",
        "summarization": "text/summarization",
        "translation": "text/translation",
        "question-answering": "text/qa",
        "token-classification": "text/ner",
        "image-classification": "vision/classification",
        "object-detection": "vision/detection",
        "automatic-speech-recognition": "audio/asr",
        "audio-classification": "audio/classification",
    }
    return mapping.get(tag)


def create_gradio_app(
    model_path: str | Path,
    task_type: str,
    title: str | None = None,
) -> Any:
    """Create a task-appropriate Gradio interface for a model.

    Args:
        model_path: Path to the model directory.
        task_type: Task type string (e.g. "text/chat", "vision/classification").
        title: Custom title for the app. Auto-generated if None.

    Returns:
        A Gradio app (gr.Blocks, gr.Interface, or gr.ChatInterface).

    Raises:
        ServingError: If gradio is not installed.
    """
    try:
        import gradio as gr
    except ImportError:
        raise ServingError(
            "gradio is required for demo generation. Install with: pip install 'forgeml[gradio]'"
        ) from None

    model_path = Path(model_path).resolve()
    label = _TASK_LABELS.get(task_type, task_type)
    app_title = title or f"ForgeML Demo - {label}"

    if task_type == "text/chat":
        return _create_chat_app(gr, model_path, app_title)
    elif task_type.startswith("text/"):
        return _create_text_app(gr, model_path, task_type, app_title)
    elif task_type.startswith("vision/"):
        return _create_vision_app(gr, model_path, task_type, app_title)
    elif task_type.startswith("audio/"):
        return _create_audio_app(gr, model_path, task_type, app_title)
    elif task_type.startswith("tabular/"):
        return _create_tabular_app(gr, model_path, task_type, app_title)
    elif task_type.startswith("multimodal/"):
        return _create_multimodal_app(gr, model_path, app_title)
    else:
        return _create_fallback_app(gr, model_path, app_title)


def _create_chat_app(gr: Any, model_path: Path, title: str) -> Any:
    """Create a chat interface for text/chat models."""

    def chat_fn(message: str, history: list[list[str]]) -> str:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(model_path))
            model = AutoModelForCausalLM.from_pretrained(str(model_path))

            inputs = tokenizer(message, return_tensors="pt")
            outputs = model.generate(**inputs, max_new_tokens=256)
            return tokenizer.decode(outputs[0], skip_special_tokens=True)
        except Exception as exc:
            return f"Error: {exc}"

    return gr.ChatInterface(fn=chat_fn, title=title)


def _create_text_app(gr: Any, model_path: Path, task_type: str, title: str) -> Any:
    """Create a text input/output interface for NER, summarization, etc."""

    input_label = "Input Text"
    output_label = "Output"

    if task_type == "text/summarization":
        input_label = "Text to Summarize"
        output_label = "Summary"
    elif task_type == "text/translation":
        input_label = "Text to Translate"
        output_label = "Translation"
    elif task_type == "text/qa":
        input_label = "Question"
        output_label = "Answer"
    elif task_type == "text/ner":
        input_label = "Text for NER"
        output_label = "Entities"

    def predict_fn(text: str) -> str:
        try:
            from transformers import pipeline

            pipe = pipeline(model=str(model_path))
            result = pipe(text)
            return json.dumps(result, indent=2, default=str)
        except Exception as exc:
            return f"Error: {exc}"

    return gr.Interface(
        fn=predict_fn,
        inputs=gr.Textbox(label=input_label, lines=5),
        outputs=gr.Textbox(label=output_label, lines=5),
        title=title,
    )


def _create_vision_app(gr: Any, model_path: Path, task_type: str, title: str) -> Any:
    """Create an image upload interface for vision models."""

    def predict_fn(image: str) -> dict[str, float] | str:
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForImageClassification

            processor = AutoImageProcessor.from_pretrained(str(model_path))
            model = AutoModelForImageClassification.from_pretrained(str(model_path))

            from PIL import Image

            img = Image.open(image)
            inputs = processor(images=img, return_tensors="pt")

            with torch.no_grad():
                outputs = model(**inputs)

            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]
            labels = model.config.id2label
            return {labels[i]: float(probs[i]) for i in range(len(probs))}
        except Exception as exc:
            return f"Error: {exc}"

    return gr.Interface(
        fn=predict_fn,
        inputs=gr.Image(type="filepath"),
        outputs=gr.Label(num_top_classes=5),
        title=title,
    )


def _create_audio_app(gr: Any, model_path: Path, task_type: str, title: str) -> Any:
    """Create an audio upload interface for ASR/classification models."""

    if task_type == "audio/asr":
        output_component = gr.Textbox(label="Transcript")
    else:
        output_component = gr.Label(label="Classification")

    def predict_fn(audio: str) -> str | dict[str, float]:
        try:
            from transformers import pipeline

            task_name = (
                "automatic-speech-recognition"
                if task_type == "audio/asr"
                else "audio-classification"
            )
            pipe = pipeline(task_name, model=str(model_path))
            result = pipe(audio)
            if isinstance(result, dict):
                return result.get("text", json.dumps(result, default=str))
            return json.dumps(result, indent=2, default=str)
        except Exception as exc:
            return f"Error: {exc}"

    return gr.Interface(
        fn=predict_fn,
        inputs=gr.Audio(type="filepath"),
        outputs=output_component,
        title=title,
    )


def _create_tabular_app(gr: Any, model_path: Path, task_type: str, title: str) -> Any:
    """Create a CSV/dataframe upload interface for tabular models."""

    def predict_fn(file: str) -> str:
        try:
            import joblib
            import pandas as pd

            model_file = model_path / "model.joblib"
            if not model_file.exists():
                return "Error: model.joblib not found in model directory"

            model = joblib.load(str(model_file))
            df = pd.read_csv(file)
            predictions = model.predict(df)
            result_df = df.copy()
            result_df["prediction"] = predictions
            return result_df.to_string(index=False)
        except Exception as exc:
            return f"Error: {exc}"

    return gr.Interface(
        fn=predict_fn,
        inputs=gr.File(label="Upload CSV", file_types=[".csv"]),
        outputs=gr.Textbox(label="Predictions", lines=10),
        title=title,
    )


def _create_multimodal_app(gr: Any, model_path: Path, title: str) -> Any:
    """Create a multimodal (image + text) interface for VLM models."""

    def predict_fn(image: str, prompt: str) -> str:
        try:
            from transformers import pipeline

            pipe = pipeline("image-to-text", model=str(model_path))
            result = pipe(image, prompt=prompt)
            if isinstance(result, list) and result:
                return result[0].get("generated_text", str(result))
            return str(result)
        except Exception as exc:
            return f"Error: {exc}"

    return gr.Interface(
        fn=predict_fn,
        inputs=[
            gr.Image(type="filepath", label="Image"),
            gr.Textbox(label="Prompt", value="Describe this image."),
        ],
        outputs=gr.Textbox(label="Response", lines=5),
        title=title,
    )


def _create_fallback_app(gr: Any, model_path: Path, title: str) -> Any:
    """Create a generic text input/output interface as fallback."""

    def predict_fn(text: str) -> str:
        try:
            from transformers import pipeline

            pipe = pipeline(model=str(model_path))
            result = pipe(text)
            return json.dumps(result, indent=2, default=str)
        except Exception as exc:
            return f"Error: {exc}"

    return gr.Interface(
        fn=predict_fn,
        inputs=gr.Textbox(label="Input", lines=3),
        outputs=gr.Textbox(label="Output", lines=5),
        title=title,
    )


def launch_gradio_demo(
    model_path: str | Path,
    task_type: str = "auto",
    port: int = 7860,
    share: bool = False,
) -> None:
    """Create and launch a Gradio demo for a model.

    Args:
        model_path: Path to the model directory.
        task_type: Task type string, or "auto" to auto-detect.
        port: Port to serve on (default: 7860).
        share: Create a public Gradio share link.

    Raises:
        ServingError: If task type cannot be determined.
    """
    model_path = Path(model_path).resolve()

    if task_type == "auto":
        detected = detect_task_type(model_path)
        if detected is None:
            raise ServingError(
                f"Cannot auto-detect task type for model at '{model_path}'.\n"
                "Specify the task type explicitly with --task, e.g.:\n"
                "  forge serve gradio --model ./output --task text/chat"
            )
        task_type = detected
        logger.info("Auto-detected task type: %s", task_type)

    app = create_gradio_app(model_path, task_type)
    app.launch(server_port=port, share=share)
