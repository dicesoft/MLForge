"""Tests for forgeml.cli.config_cmd — interactive config editor logic."""

from __future__ import annotations

from forgeml.cli.config_cmd import (
    _build_section_menu,
    _OPTIONAL_SECTIONS,
)


class TestBuildSectionMenu:
    """Tests for _build_section_menu including remove entries."""

    def test_optional_section_present_shows_remove(self):
        """When an optional section exists in data, a remove entry should appear."""
        data = {
            "task": {"type": "text/chat"},
            "model": {"name": "test"},
            "optuna": {"metric": "eval_loss", "direction": "minimize"},
        }
        menu = _build_section_menu(data, "text/chat")
        keys = [k for k, _ in menu]
        assert "optuna" in keys
        assert "__remove__optuna" in keys

    def test_optional_section_absent_no_remove(self):
        """When an optional section is not in data, no remove entry should appear."""
        data = {
            "task": {"type": "text/chat"},
            "model": {"name": "test"},
        }
        menu = _build_section_menu(data, "text/chat")
        keys = [k for k, _ in menu]
        # optuna not in data → should have "+ Add" but not remove
        assert "optuna" in keys
        assert "__remove__optuna" not in keys

    def test_remove_entry_label_format(self):
        """Remove entries should have red styling and '- Remove' prefix."""
        data = {
            "task": {"type": "text/chat"},
            "augmentation": {"enabled": True},
        }
        menu = _build_section_menu(data, "text/chat")
        for key, label in menu:
            if key == "__remove__augmentation":
                assert "Remove augmentation" in label
                break
        else:
            raise AssertionError("__remove__augmentation not found in menu")

    def test_modality_section_present_shows_remove(self):
        """Modality-specific sections (like lora for text/) should also get remove."""
        data = {
            "task": {"type": "text/chat"},
            "model": {"name": "test"},
            "lora": {"enabled": True, "rank": 16},
        }
        menu = _build_section_menu(data, "text/chat")
        keys = [k for k, _ in menu]
        assert "lora" in keys
        assert "__remove__lora" in keys

    def test_modality_section_absent_no_remove(self):
        """Absent modality section should show '+ Add' without remove."""
        data = {
            "task": {"type": "text/chat"},
            "model": {"name": "test"},
        }
        menu = _build_section_menu(data, "text/chat")
        keys = [k for k, _ in menu]
        assert "lora" in keys
        assert "__remove__lora" not in keys

    def test_multiple_optional_sections_each_get_remove(self):
        """Each present optional section gets its own remove entry."""
        data = {
            "task": {"type": "text/chat"},
            "optuna": {"metric": "eval_loss"},
            "augmentation": {"enabled": True},
            "publishing": {"private": False},
        }
        menu = _build_section_menu(data, "text/chat")
        keys = [k for k, _ in menu]
        assert "__remove__optuna" in keys
        assert "__remove__augmentation" in keys
        assert "__remove__publishing" in keys
        # Absent sections should not have remove
        assert "__remove__evaluation" not in keys

    def test_core_sections_no_remove(self):
        """Core sections (task, model, training, etc.) should never have remove entries."""
        data = {
            "task": {"type": "text/chat"},
            "model": {"name": "test"},
            "training": {"epochs": 3},
        }
        menu = _build_section_menu(data, "text/chat")
        keys = [k for k, _ in menu]
        assert "__remove__task" not in keys
        assert "__remove__model" not in keys
        assert "__remove__training" not in keys

    def test_save_and_discard_always_present(self):
        """Save and discard actions should always be at the end."""
        data = {"task": {"type": "text/chat"}}
        menu = _build_section_menu(data, "text/chat")
        keys = [k for k, _ in menu]
        assert keys[-2] == "__save__"
        assert keys[-1] == "__discard__"
