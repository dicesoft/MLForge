"""Unit tests for consolidated backend registration (Phase 0.2)."""

from __future__ import annotations

from forgeml.backends.base import BaseBackend
from forgeml.backends.registry import (
    _REGISTRY,
    _build_extra_map,
    _build_modality_priority,
    get_extra_name,
    registered_backend_names,
)


class TestConsolidatedRegistration:
    """Tests for dynamically built extra map and priority from class attributes."""

    def test_registry_not_empty(self) -> None:
        """At least some backends should be discovered."""
        assert len(_REGISTRY) > 0

    def test_all_backends_have_extra_name(self) -> None:
        """Every registered backend class should have extra_name as a ClassVar."""
        for name, cls in _REGISTRY.items():
            assert hasattr(cls, "extra_name"), f"Backend {name} missing extra_name"

    def test_all_backends_have_priority(self) -> None:
        """Every registered backend class should have priority as a ClassVar."""
        for name, cls in _REGISTRY.items():
            assert hasattr(cls, "priority"), f"Backend {name} missing priority"
            assert isinstance(cls.priority, int), f"Backend {name} priority is not int"

    def test_extra_map_built_dynamically(self) -> None:
        extra_map = _build_extra_map()
        # Check known mappings
        assert extra_map.get("whisper") == "audio"
        assert extra_map.get("sklearn") == "tabular"
        assert extra_map.get("trl-dpo") == "trl"
        assert extra_map.get("sentence-transformers") == "embeddings"
        assert extra_map.get("vision-classification") == "vision"
        assert extra_map.get("diffusers") == "diffusion"
        assert extra_map.get("llava") == "multimodal"
        assert extra_map.get("prophet") == "timeseries"

    def test_modality_priority_built_dynamically(self) -> None:
        priority = _build_modality_priority()
        # All five modalities should be present
        assert "text" in priority
        assert "vision" in priority
        assert "audio" in priority
        assert "multimodal" in priority
        assert "tabular" in priority

    def test_text_priority_order(self) -> None:
        priority = _build_modality_priority()
        text_backends = priority["text"]
        # unsloth should be before trl (priority 0 < 10)
        if "unsloth" in text_backends and "trl" in text_backends:
            assert text_backends.index("unsloth") < text_backends.index("trl")

    def test_vision_priority_order(self) -> None:
        priority = _build_modality_priority()
        vision_backends = priority["vision"]
        # vision-classification should be before ultralytics (priority 0 < 10)
        if "vision-classification" in vision_backends and "ultralytics" in vision_backends:
            assert vision_backends.index("vision-classification") < vision_backends.index(
                "ultralytics"
            )

    def test_tabular_priority_order(self) -> None:
        priority = _build_modality_priority()
        tabular_backends = priority["tabular"]
        # sklearn should be before xgboost (priority 0 < 10)
        if "sklearn" in tabular_backends and "xgboost" in tabular_backends:
            assert tabular_backends.index("sklearn") < tabular_backends.index("xgboost")

    def test_get_extra_name_function(self) -> None:
        assert get_extra_name("whisper") == "audio"
        assert get_extra_name("sklearn") == "tabular"
        assert get_extra_name("nonexistent") == "nonexistent"

    def test_registered_backend_names_returns_set(self) -> None:
        names = registered_backend_names()
        assert isinstance(names, set)
        assert len(names) > 0

    def test_base_backend_default_class_vars(self) -> None:
        """BaseBackend defaults: extra_name='', priority=100."""
        assert BaseBackend.extra_name == ""
        assert BaseBackend.priority == 100
