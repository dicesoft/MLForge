"""Tests for forgeml.config.suggestions — task-aware smart defaults."""

from __future__ import annotations

from forgeml.config.suggestions import get_section_suggestions

# ── Optuna ────────────────────────────────────────────────────────────────────


class TestOptunaSuggestions:
    def test_text_ner(self):
        s = get_section_suggestions("text/ner", "optuna")
        assert s["metric"] == "eval_f1"
        assert s["direction"] == "maximize"
        assert s["n_trials"] == 20

    def test_text_ner_search_space(self):
        s = get_section_suggestions("text/ner", "optuna")
        ss = s["search_space"]
        assert "learning_rate" in ss
        assert ss["learning_rate"]["log"] is True
        assert "batch_size" in ss
        assert "epochs" in ss
        assert "weight_decay" in ss
        assert "warmup_steps" in ss

    def test_text_qa(self):
        s = get_section_suggestions("text/qa", "optuna")
        assert s["metric"] == "eval_f1"
        assert s["direction"] == "maximize"

    def test_text_qa_search_space(self):
        s = get_section_suggestions("text/qa", "optuna")
        ss = s["search_space"]
        assert "learning_rate" in ss
        assert "batch_size" in ss

    def test_audio_asr(self):
        s = get_section_suggestions("audio/asr", "optuna")
        assert s["metric"] == "eval_wer"
        assert s["direction"] == "minimize"

    def test_audio_asr_search_space(self):
        s = get_section_suggestions("audio/asr", "optuna")
        ss = s["search_space"]
        assert "learning_rate" in ss
        assert ss["learning_rate"]["log"] is True
        assert "epochs" in ss
        assert "batch_size" in ss

    def test_vision_classification(self):
        s = get_section_suggestions("vision/classification", "optuna")
        assert s["metric"] == "eval_accuracy"
        assert s["direction"] == "maximize"

    def test_vision_classification_search_space(self):
        s = get_section_suggestions("vision/classification", "optuna")
        ss = s["search_space"]
        assert "learning_rate" in ss
        assert "epochs" in ss
        assert "batch_size" in ss
        assert ss["epochs"]["low"] == 5
        assert ss["epochs"]["high"] == 50

    def test_tabular_classification(self):
        s = get_section_suggestions("tabular/classification", "optuna")
        assert s["metric"] == "cv_f1_mean"
        assert s["direction"] == "maximize"

    def test_tabular_classification_search_space(self):
        s = get_section_suggestions("tabular/classification", "optuna")
        ss = s["search_space"]
        assert "learning_rate" in ss
        assert "cv_folds" in ss
        assert ss["learning_rate"]["high"] == 1.0

    def test_tabular_regression(self):
        s = get_section_suggestions("tabular/regression", "optuna")
        assert s["metric"] == "cv_rmse_mean"
        assert s["direction"] == "minimize"

    def test_tabular_regression_search_space(self):
        s = get_section_suggestions("tabular/regression", "optuna")
        ss = s["search_space"]
        assert "learning_rate" in ss
        assert "cv_folds" in ss

    def test_text_wildcard_search_space(self):
        """text/chat should match the text/* pattern with LLM-appropriate params."""
        s = get_section_suggestions("text/chat", "optuna")
        ss = s["search_space"]
        assert "learning_rate" in ss
        assert "epochs" in ss
        assert "weight_decay" in ss
        assert "warmup_steps" in ss
        # text/* should NOT include batch_size (unlike text/ner, text/qa)
        assert "batch_size" not in ss

    def test_default_fallback(self):
        s = get_section_suggestions("multimodal/vlm", "optuna")
        assert s["metric"] == "eval_loss"
        assert s["direction"] == "minimize"
        assert s["n_trials"] == 20
        assert s["sampler"] == "tpe"
        assert s["pruner"] == "median"

    def test_default_fallback_search_space(self):
        s = get_section_suggestions("multimodal/vlm", "optuna")
        ss = s["search_space"]
        assert "learning_rate" in ss
        assert "epochs" in ss


# ── Evaluation ────────────────────────────────────────────────────────────────


class TestEvaluationSuggestions:
    def test_text_wildcard(self):
        s = get_section_suggestions("text/chat", "evaluation")
        assert "arc_challenge" in s["tasks"]
        assert s["num_fewshot"] == 0

    def test_audio_wildcard(self):
        s = get_section_suggestions("audio/asr", "evaluation")
        assert s["tasks"] == []
        assert s["batch_size"] == 8

    def test_tabular_wildcard(self):
        s = get_section_suggestions("tabular/regression", "evaluation")
        assert s["batch_size"] == 32

    def test_no_match(self):
        s = get_section_suggestions("vision/classification", "evaluation")
        assert s == {}


# ── Augmentation ──────────────────────────────────────────────────────────────


class TestAugmentationSuggestions:
    def test_vision_classification(self):
        s = get_section_suggestions("vision/classification", "augmentation")
        assert s["enabled"] is True
        assert "random_flip" in s["methods"]
        assert "color_jitter" in s["methods"]
        assert s["strength"] == 0.5

    def test_vision_object_detection(self):
        s = get_section_suggestions("vision/object_detection", "augmentation")
        assert s["methods"] == ["random_flip"]
        assert s["strength"] == 0.3

    def test_audio_wildcard(self):
        s = get_section_suggestions("audio/tts", "augmentation")
        assert "time_stretch" in s["methods"]

    def test_text_wildcard(self):
        s = get_section_suggestions("text/summarization", "augmentation")
        assert s["methods"] == ["synonym_replacement"]

    def test_default_fallback(self):
        s = get_section_suggestions("multimodal/vlm", "augmentation")
        assert s["enabled"] is True
        assert s["strength"] == 0.5
        assert "methods" not in s


# ── Export ────────────────────────────────────────────────────────────────────


class TestExportSuggestions:
    def test_vision(self):
        s = get_section_suggestions("vision/classification", "export")
        assert s["format"] == "onnx"
        assert s["opset_version"] == 17

    def test_tabular(self):
        s = get_section_suggestions("tabular/regression", "export")
        assert s["format"] == "onnx"

    def test_text(self):
        s = get_section_suggestions("text/chat", "export")
        assert s["format"] == "onnx"

    def test_no_match(self):
        s = get_section_suggestions("audio/asr", "export")
        assert s == {}


# ── Publishing ────────────────────────────────────────────────────────────────


class TestPublishingSuggestions:
    def test_any_task(self):
        s = get_section_suggestions("text/chat", "publishing")
        assert s["private"] is False
        assert "ForgeML" in s["commit_message"]

    def test_any_task_vision(self):
        s = get_section_suggestions("vision/classification", "publishing")
        assert s["private"] is False


# ── Llamacpp & Ollama ─────────────────────────────────────────────────────────


class TestLlamacppSuggestions:
    def test_text(self):
        s = get_section_suggestions("text/chat", "llamacpp")
        assert s["convert"] is True
        assert s["quant_type"] == "q4_k_m"

    def test_non_text(self):
        s = get_section_suggestions("vision/classification", "llamacpp")
        assert s == {}


class TestOllamaSuggestions:
    def test_text(self):
        s = get_section_suggestions("text/ner", "ollama")
        assert s["create"] is True

    def test_non_text(self):
        s = get_section_suggestions("audio/asr", "ollama")
        assert s == {}


# ── Edge cases ────────────────────────────────────────────────────────────────


class TestEdgeCases:
    def test_unknown_section(self):
        assert get_section_suggestions("text/chat", "nonexistent") == {}

    def test_empty_task_type(self):
        # Should still match "*" catch-all patterns
        s = get_section_suggestions("", "optuna")
        assert s["metric"] == "eval_loss"
        assert "search_space" in s

    def test_returns_copy(self):
        """Returned dict should be a copy, not a reference to internal data."""
        s1 = get_section_suggestions("text/chat", "optuna")
        s2 = get_section_suggestions("text/chat", "optuna")
        s1["metric"] = "modified"
        assert s2["metric"] != "modified"
