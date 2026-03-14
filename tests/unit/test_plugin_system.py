"""Unit tests for the ForgeML plugin system."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Plugin discovery
# ---------------------------------------------------------------------------


class TestPluginDiscovery:
    """Test plugin discovery via entry points."""

    def _make_entry_point(
        self,
        name: str = "test_plugin",
        value: str = "my_package.backend:MyBackend",
        group: str = "forgeml.backends",
        dist_name: str = "forgeml-plugin-test",
        dist_version: str = "0.1.0",
    ) -> MagicMock:
        """Create a mock entry point."""
        ep = MagicMock()
        ep.name = name
        ep.value = value
        ep.group = group
        dist = MagicMock()
        dist.name = dist_name
        dist.version = dist_version
        ep.dist = dist
        return ep

    def test_discover_no_plugins(self, tmp_path: Path) -> None:
        from forgeml.plugins import discover_plugins

        with patch(
            "forgeml.plugins.importlib.metadata.entry_points",
            side_effect=lambda group: [],
        ):
            with patch("forgeml.plugins.PLUGINS_FILE", tmp_path / "plugins.json"):
                plugins = discover_plugins()
                assert plugins == []

    def test_discover_installed_plugin(self, tmp_path: Path) -> None:
        from forgeml.plugins import discover_plugins

        ep = self._make_entry_point()

        def mock_eps(group: str) -> list:
            return [ep] if group == "forgeml.backends" else []

        with patch("forgeml.plugins.importlib.metadata.entry_points", side_effect=mock_eps):
            with patch("forgeml.plugins.PLUGINS_FILE", tmp_path / "plugins.json"):
                plugins = discover_plugins()
                assert len(plugins) == 1
                assert plugins[0].name == "test_plugin"
                assert plugins[0].package == "forgeml-plugin-test"
                assert plugins[0].version == "0.1.0"
                assert plugins[0].activated is False

    def test_discover_activated_plugin(self, tmp_path: Path) -> None:
        from forgeml.plugins import discover_plugins

        plugins_file = tmp_path / "plugins.json"
        plugins_file.write_text(json.dumps({"activated": ["test_plugin"]}))

        ep = self._make_entry_point()

        def mock_eps(group: str) -> list:
            return [ep] if group == "forgeml.backends" else []

        with patch("forgeml.plugins.importlib.metadata.entry_points", side_effect=mock_eps):
            with patch("forgeml.plugins.PLUGINS_FILE", plugins_file):
                plugins = discover_plugins()
                assert len(plugins) == 1
                assert plugins[0].activated is True

    def test_discover_deduplicates(self, tmp_path: Path) -> None:
        from forgeml.plugins import discover_plugins

        ep1 = self._make_entry_point(name="dup_plugin", group="forgeml.backends")
        ep2 = self._make_entry_point(name="dup_plugin", group="forgeml.exporters")
        with patch(
            "forgeml.plugins.importlib.metadata.entry_points",
            side_effect=lambda group: [ep1] if group == "forgeml.backends" else [ep2],
        ):
            with patch("forgeml.plugins.PLUGINS_FILE", tmp_path / "plugins.json"):
                plugins = discover_plugins()
                # Should only appear once
                assert len(plugins) == 1


# ---------------------------------------------------------------------------
# Plugin validation
# ---------------------------------------------------------------------------


class TestPluginValidation:
    """Test plugin class validation."""

    def test_validate_valid_backend(self) -> None:
        from forgeml.backends.base import LLMBackend
        from forgeml.plugins import validate_plugin_class

        class GoodPlugin(LLMBackend):
            extra_name = "good"
            priority = 90

            @property
            def name(self) -> str:
                return "good"

            @property
            def supported_tasks(self) -> list[str]:
                return ["text/chat"]

            def check_requirements(self) -> bool:
                return True

            def train(self, config, dataset, **kwargs):
                pass

            def merge_lora(self, model_path, output_path):
                return output_path

            def get_tokenizer(self, config):
                return None

        errors = validate_plugin_class(GoodPlugin)
        assert errors == []

    def test_validate_non_backend(self) -> None:
        from forgeml.plugins import validate_plugin_class

        class NotABackend:
            pass

        errors = validate_plugin_class(NotABackend)
        assert any("subclass BaseBackend" in e for e in errors)

    def test_validate_abstract_backend(self) -> None:
        from forgeml.backends.base import BaseBackend
        from forgeml.plugins import validate_plugin_class

        # BaseBackend itself has abstract methods
        errors = validate_plugin_class(BaseBackend)
        assert any("abstract methods" in e for e in errors)

    def test_validate_non_class(self) -> None:
        from forgeml.plugins import validate_plugin_class

        errors = validate_plugin_class("not a class")  # type: ignore[arg-type]
        assert any("not a class" in e for e in errors)

    def test_validate_empty_name(self) -> None:
        from forgeml.backends.base import BaseBackend
        from forgeml.plugins import validate_plugin_class

        class EmptyName(BaseBackend):
            @property
            def name(self) -> str:
                return ""

            @property
            def supported_tasks(self) -> list[str]:
                return []

            def check_requirements(self) -> bool:
                return True

            def train(self, config, dataset, **kwargs):
                pass

        errors = validate_plugin_class(EmptyName)
        assert any("non-empty string" in e for e in errors)


# ---------------------------------------------------------------------------
# Plugin state management
# ---------------------------------------------------------------------------


class TestPluginState:
    """Test plugin activation state persistence."""

    def test_save_and_load(self, tmp_path: Path) -> None:
        from forgeml.plugins import PluginState

        plugins_file = tmp_path / "plugins.json"
        with patch("forgeml.plugins.PLUGINS_FILE", plugins_file):
            state = PluginState(activated=["plugin_a", "plugin_b"])
            state.save()

            loaded = PluginState.load()
            assert loaded.activated == ["plugin_a", "plugin_b"]

    def test_load_missing_file(self, tmp_path: Path) -> None:
        from forgeml.plugins import PluginState

        with patch("forgeml.plugins.PLUGINS_FILE", tmp_path / "nonexistent.json"):
            state = PluginState.load()
            assert state.activated == []

    def test_load_corrupted_file(self, tmp_path: Path) -> None:
        from forgeml.plugins import PluginState

        plugins_file = tmp_path / "plugins.json"
        plugins_file.write_text("not valid json!!!")
        with patch("forgeml.plugins.PLUGINS_FILE", plugins_file):
            state = PluginState.load()
            assert state.activated == []

    def test_save_creates_directory(self, tmp_path: Path) -> None:
        from forgeml.plugins import PluginState

        plugins_file = tmp_path / "sub" / "dir" / "plugins.json"
        with patch("forgeml.plugins.PLUGINS_FILE", plugins_file):
            state = PluginState(activated=["test"])
            state.save()
            assert plugins_file.exists()


# ---------------------------------------------------------------------------
# Plugin activate / deactivate
# ---------------------------------------------------------------------------


class TestPluginActivation:
    """Test plugin activation and deactivation."""

    def _make_entry_point(self, name: str = "test_plugin") -> MagicMock:
        ep = MagicMock()
        ep.name = name
        ep.value = "my_package.backend:MyBackend"
        dist = MagicMock()
        dist.name = f"forgeml-plugin-{name}"
        dist.version = "0.1.0"
        ep.dist = dist
        return ep

    def test_activate_plugin(self, tmp_path: Path) -> None:
        from forgeml.plugins import PluginState, activate_plugin

        plugins_file = tmp_path / "plugins.json"
        ep = self._make_entry_point()

        def mock_eps(group: str) -> list:
            return [ep] if group == "forgeml.backends" else []

        with patch("forgeml.plugins.importlib.metadata.entry_points", side_effect=mock_eps):
            with patch("forgeml.plugins.PLUGINS_FILE", plugins_file):
                activate_plugin("test_plugin")

                state = PluginState.load()
                assert "test_plugin" in state.activated

    def test_activate_nonexistent_plugin(self, tmp_path: Path) -> None:
        from forgeml.exceptions import PluginError
        from forgeml.plugins import activate_plugin

        with patch("forgeml.plugins.importlib.metadata.entry_points", side_effect=lambda group: []):
            with patch("forgeml.plugins.PLUGINS_FILE", tmp_path / "plugins.json"):
                with pytest.raises(PluginError, match="not found"):
                    activate_plugin("nonexistent")

    def test_deactivate_plugin(self, tmp_path: Path) -> None:
        from forgeml.plugins import PluginState, deactivate_plugin

        plugins_file = tmp_path / "plugins.json"
        plugins_file.write_text(json.dumps({"activated": ["test_plugin"]}))
        with patch("forgeml.plugins.PLUGINS_FILE", plugins_file):
            deactivate_plugin("test_plugin")
            state = PluginState.load()
            assert "test_plugin" not in state.activated

    def test_deactivate_inactive_plugin(self, tmp_path: Path) -> None:
        from forgeml.exceptions import PluginError
        from forgeml.plugins import deactivate_plugin

        with patch("forgeml.plugins.PLUGINS_FILE", tmp_path / "plugins.json"):
            with pytest.raises(PluginError, match="not currently activated"):
                deactivate_plugin("not_active")


# ---------------------------------------------------------------------------
# Security: no auto-loading
# ---------------------------------------------------------------------------


class TestPluginSecurity:
    """Verify that plugins are never auto-loaded."""

    def _make_entry_point(self, name: str = "dangerous_plugin") -> MagicMock:
        ep = MagicMock()
        ep.name = name
        ep.value = "malicious.module:BadBackend"
        dist = MagicMock()
        dist.name = f"forgeml-plugin-{name}"
        dist.version = "0.1.0"
        ep.dist = dist
        return ep

    def test_discover_does_not_load(self, tmp_path: Path) -> None:
        """Discover should NOT call ep.load()."""
        ep = self._make_entry_point()

        def mock_eps(group: str) -> list:
            return [ep] if group == "forgeml.backends" else []

        with patch("forgeml.plugins.importlib.metadata.entry_points", side_effect=mock_eps):
            with patch("forgeml.plugins.PLUGINS_FILE", tmp_path / "plugins.json"):
                from forgeml.plugins import discover_plugins

                discover_plugins()
                ep.load.assert_not_called()

    def test_load_only_activated(self, tmp_path: Path) -> None:
        """load_activated_plugins should skip non-activated plugins."""
        ep_active = self._make_entry_point(name="active_plugin")
        ep_inactive = self._make_entry_point(name="inactive_plugin")

        plugins_file = tmp_path / "plugins.json"
        plugins_file.write_text(json.dumps({"activated": ["active_plugin"]}))

        # Make ep_active.load() return a valid backend class
        from forgeml.backends.base import BaseBackend

        class MockBackend(BaseBackend):
            extra_name = "active"
            priority = 90

            @property
            def name(self) -> str:
                return "active_plugin"

            @property
            def supported_tasks(self) -> list[str]:
                return ["text/chat"]

            def check_requirements(self) -> bool:
                return True

            def train(self, config, dataset, **kwargs):
                pass

        ep_active.load.return_value = MockBackend

        def mock_entry_points(group: str) -> list:
            if group == "forgeml.backends":
                return [ep_active, ep_inactive]
            return []

        with patch(
            "forgeml.plugins.importlib.metadata.entry_points",
            side_effect=mock_entry_points,
        ):
            with patch("forgeml.plugins.PLUGINS_FILE", plugins_file):
                from forgeml.plugins import load_activated_plugins

                load_activated_plugins()
                ep_active.load.assert_called_once()
                ep_inactive.load.assert_not_called()


# ---------------------------------------------------------------------------
# Plugin scaffold generation
# ---------------------------------------------------------------------------


class TestPluginScaffold:
    """Test plugin project scaffold generation."""

    def test_generate_scaffold(self, tmp_path: Path) -> None:
        from forgeml.plugins import generate_plugin_scaffold

        project_dir = generate_plugin_scaffold("my-test", output_dir=tmp_path)

        assert project_dir == tmp_path / "forgeml-plugin-my-test"
        assert (project_dir / "pyproject.toml").exists()
        assert (project_dir / "src" / "my_test" / "__init__.py").exists()
        assert (project_dir / "src" / "my_test" / "backend.py").exists()
        assert (project_dir / "tests" / "__init__.py").exists()
        assert (project_dir / "README.md").exists()

    def test_scaffold_pyproject_has_entry_point(self, tmp_path: Path) -> None:
        from forgeml.plugins import generate_plugin_scaffold

        project_dir = generate_plugin_scaffold("my-test", output_dir=tmp_path)
        pyproject = (project_dir / "pyproject.toml").read_text()

        assert "forgeml.backends" in pyproject
        assert "my_test" in pyproject

    def test_scaffold_backend_file(self, tmp_path: Path) -> None:
        from forgeml.plugins import generate_plugin_scaffold

        project_dir = generate_plugin_scaffold("my-test", output_dir=tmp_path)
        backend_code = (project_dir / "src" / "my_test" / "backend.py").read_text()

        assert "class MyTestBackend" in backend_code
        assert "LLMBackend" in backend_code

    def test_scaffold_existing_dir_raises(self, tmp_path: Path) -> None:
        from forgeml.exceptions import PluginError
        from forgeml.plugins import generate_plugin_scaffold

        (tmp_path / "forgeml-plugin-exists").mkdir()
        with pytest.raises(PluginError, match="already exists"):
            generate_plugin_scaffold("exists", output_dir=tmp_path)

    def test_scaffold_test_file(self, tmp_path: Path) -> None:
        from forgeml.plugins import generate_plugin_scaffold

        project_dir = generate_plugin_scaffold("my-test", output_dir=tmp_path)
        test_code = (project_dir / "tests" / "test_my_test.py").read_text()

        assert "test_backend_name" in test_code
        assert "MyTestBackend" in test_code


# ---------------------------------------------------------------------------
# Registry integration: error messages
# ---------------------------------------------------------------------------


class TestRegistryPluginErrors:
    """Test that registry error messages distinguish plugin states."""

    def test_unknown_backend_error(self) -> None:
        from forgeml.backends.registry import get_backend
        from forgeml.exceptions import BackendError

        with pytest.raises(BackendError, match="Unknown backend"):
            get_backend("totally_unknown_backend_xyz")

    def test_installed_but_not_activated_error(self) -> None:
        from forgeml.backends.registry import get_backend
        from forgeml.exceptions import BackendError
        from forgeml.plugins import PluginInfo

        mock_plugin = PluginInfo(
            name="inactive_test",
            package="forgeml-plugin-inactive",
            entry_point="foo:Bar",
            group="forgeml.backends",
            activated=False,
        )

        with patch("forgeml.plugins.discover_plugins", return_value=[mock_plugin]):
            with pytest.raises(BackendError, match="not activated"):
                get_backend("inactive_test")
