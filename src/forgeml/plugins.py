"""Plugin discovery and management for ForgeML.

Plugins are third-party packages that extend ForgeML with new backends,
exporters, or other capabilities. They use Python entry points for discovery
and require explicit activation before they are loaded.

Security model:
- Plugins are discovered via ``importlib.metadata.entry_points()``
- Plugins are NOT auto-loaded -- they must be explicitly activated
- Activated plugins are stored in ``~/.forgeml/plugins.json``
- Only activated plugins are loaded into the backend registry
"""

from __future__ import annotations

import importlib.metadata
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from forgeml.constants import FORGEML_HOME
from forgeml.exceptions import PluginError

logger = logging.getLogger(__name__)

PLUGINS_FILE = Path(FORGEML_HOME) / "plugins.json"

# Entry point groups
EP_GROUP_BACKENDS = "forgeml.backends"
EP_GROUP_EXPORTERS = "forgeml.exporters"
_ALL_GROUPS = (EP_GROUP_BACKENDS, EP_GROUP_EXPORTERS)


@dataclass
class PluginInfo:
    """Information about a discovered plugin."""

    name: str
    package: str
    entry_point: str
    group: str
    version: str = ""
    activated: bool = False
    loaded: bool = False
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PluginState:
    """Persistent plugin activation state."""

    activated: list[str] = field(default_factory=list)

    def save(self) -> None:
        """Save plugin state to disk."""
        PLUGINS_FILE.parent.mkdir(parents=True, exist_ok=True)
        PLUGINS_FILE.write_text(
            json.dumps({"activated": self.activated}, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls) -> PluginState:
        """Load plugin state from disk."""
        if not PLUGINS_FILE.exists():
            return cls()
        try:
            data = json.loads(PLUGINS_FILE.read_text(encoding="utf-8"))
            return cls(activated=data.get("activated", []))
        except (json.JSONDecodeError, OSError) as exc:
            logger.debug("Failed to load plugin state: %s", exc)
            return cls()


def discover_plugins() -> list[PluginInfo]:
    """Discover installed ForgeML plugins via entry points.

    Scans all registered entry point groups for ForgeML plugins.
    Does NOT load or activate them -- only discovers what's available.

    Returns:
        List of PluginInfo for all discovered plugins.
    """
    state = PluginState.load()
    plugins: list[PluginInfo] = []
    seen: set[str] = set()

    for group in _ALL_GROUPS:
        try:
            eps = importlib.metadata.entry_points(group=group)
        except TypeError:
            # Python 3.9 compat: entry_points() doesn't accept group kwarg
            all_eps = importlib.metadata.entry_points()
            eps = all_eps.get(group, [])  # type: ignore[union-attr]

        for ep in eps:
            if ep.name in seen:
                continue
            seen.add(ep.name)

            # Get package version
            version = ""
            dist = ep.dist
            if dist is not None:
                version = dist.version

            plugins.append(
                PluginInfo(
                    name=ep.name,
                    package=dist.name if dist else "",
                    entry_point=str(ep.value),
                    group=group,
                    version=version,
                    activated=ep.name in state.activated,
                )
            )

    return plugins


def validate_plugin_class(cls: type) -> list[str]:
    """Validate that a plugin class meets ForgeML requirements.

    Args:
        cls: The class to validate.

    Returns:
        List of validation error messages (empty = valid).
    """
    from forgeml.backends.base import BaseBackend

    errors: list[str] = []

    if not isinstance(cls, type):
        errors.append(f"{cls!r} is not a class")
        return errors

    if not issubclass(cls, BaseBackend):
        errors.append(f"{cls.__name__} must subclass BaseBackend")

    abstract_methods = getattr(cls, "__abstractmethods__", set())
    if abstract_methods:
        errors.append(
            f"{cls.__name__} has unimplemented abstract methods: "
            f"{', '.join(sorted(abstract_methods))}"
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


def load_activated_plugins() -> list[PluginInfo]:
    """Load only activated plugins into the backend registry.

    This is the safe entry point called during backend discovery.
    Only plugins that have been explicitly activated are loaded.

    Returns:
        List of PluginInfo for loaded plugins (with load status).
    """
    from forgeml.backends.base import BaseBackend
    from forgeml.backends.registry import register_backend

    state = PluginState.load()
    if not state.activated:
        return []

    loaded: list[PluginInfo] = []

    for group in _ALL_GROUPS:
        try:
            eps = importlib.metadata.entry_points(group=group)
        except TypeError:
            all_eps = importlib.metadata.entry_points()
            eps = all_eps.get(group, [])  # type: ignore[union-attr]

        for ep in eps:
            if ep.name not in state.activated:
                continue

            version = ""
            dist = ep.dist
            if dist is not None:
                version = dist.version

            info = PluginInfo(
                name=ep.name,
                package=dist.name if dist else "",
                entry_point=str(ep.value),
                group=group,
                version=version,
                activated=True,
            )

            try:
                cls = ep.load()
                if isinstance(cls, type) and issubclass(cls, BaseBackend):
                    validation_errors = validate_plugin_class(cls)
                    if validation_errors:
                        info.error = "; ".join(validation_errors)
                        logger.warning(
                            "Plugin %s validation failed: %s",
                            ep.name,
                            info.error,
                        )
                    else:
                        instance = cls()
                        register_backend(instance.name, cls)
                        info.loaded = True
                        logger.info(
                            "Loaded plugin backend: %s (%s v%s)",
                            instance.name,
                            info.package,
                            info.version,
                        )
                else:
                    info.error = f"{ep.name} is not a BaseBackend subclass"
                    logger.warning("Plugin %s is not a BaseBackend subclass", ep.name)
            except Exception as exc:
                info.error = str(exc)
                logger.debug("Failed to load plugin %s: %s", ep.name, exc)

            loaded.append(info)

    return loaded


def activate_plugin(name: str) -> None:
    """Activate a plugin by name.

    Args:
        name: Plugin name to activate.

    Raises:
        PluginError: If the plugin is not found.
    """
    plugins = discover_plugins()
    plugin_names = {p.name for p in plugins}

    if name not in plugin_names:
        available = ", ".join(sorted(plugin_names)) or "(none found)"
        raise PluginError(
            f"Plugin '{name}' not found. Available plugins: {available}. "
            f"Install a plugin first: pip install forgeml-plugin-{name}"
        )

    state = PluginState.load()
    if name not in state.activated:
        state.activated.append(name)
        state.save()


def deactivate_plugin(name: str) -> None:
    """Deactivate a plugin by name.

    Args:
        name: Plugin name to deactivate.

    Raises:
        PluginError: If the plugin is not currently activated.
    """
    state = PluginState.load()
    if name not in state.activated:
        raise PluginError(f"Plugin '{name}' is not currently activated.")
    state.activated.remove(name)
    state.save()


def generate_plugin_scaffold(name: str, output_dir: Path | None = None) -> Path:
    """Generate a plugin project scaffold.

    Creates a minimal Python package structure with the correct entry point
    configuration for a ForgeML plugin.

    Args:
        name: Plugin name (e.g., "my-backend").
        output_dir: Where to create the scaffold. Defaults to current directory.

    Returns:
        Path to the created project directory.

    Raises:
        PluginError: If the directory already exists.
    """
    if output_dir is None:
        output_dir = Path.cwd()

    project_name = f"forgeml-plugin-{name}"
    module_name = name.replace("-", "_")
    project_dir = output_dir / project_name

    if project_dir.exists():
        raise PluginError(f"Directory already exists: {project_dir}")

    project_dir.mkdir(parents=True)

    # pyproject.toml
    pyproject_content = f"""\
[build-system]
requires = ["setuptools>=68.0"]
build-backend = "setuptools.build_meta"

[project]
name = "{project_name}"
version = "0.1.0"
description = "ForgeML plugin: {name}"
requires-python = ">=3.10"
dependencies = [
    "forgeml",
]

[project.entry-points."forgeml.backends"]
{module_name} = "{module_name}.backend:{module_name.title().replace("_", "")}Backend"

[tool.setuptools.packages.find]
where = ["src"]
"""
    (project_dir / "pyproject.toml").write_text(pyproject_content, encoding="utf-8")

    # Source directory
    src_dir = project_dir / "src" / module_name
    src_dir.mkdir(parents=True)

    # __init__.py
    (src_dir / "__init__.py").write_text(
        f'"""ForgeML plugin: {name}."""\n',
        encoding="utf-8",
    )

    # backend.py
    class_name = module_name.title().replace("_", "") + "Backend"
    backend_content = f"""\
\"\"\"ForgeML plugin backend: {name}.\"\"\"

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from forgeml.backends.base import LLMBackend

if TYPE_CHECKING:
    from forgeml.backends.callbacks import TrainingCallback
    from forgeml.backends.result import TrainResult
    from forgeml.config.models import ForgeConfig


class {class_name}(LLMBackend):
    \"\"\"Example plugin backend for ForgeML.

    Replace this with your actual backend implementation.
    \"\"\"

    extra_name = "{module_name}"
    priority = 90

    @property
    def name(self) -> str:
        return "{module_name}"

    @property
    def supported_tasks(self) -> list[str]:
        return ["text/chat", "text/instruction"]

    def check_requirements(self) -> bool:
        return True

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
        raise NotImplementedError("Implement your training logic here.")

    def merge_lora(self, model_path: str, output_path: str) -> str:
        raise NotImplementedError("Implement LoRA merge if applicable.")

    def get_tokenizer(self, config: ForgeConfig) -> Any:
        raise NotImplementedError("Implement tokenizer loading.")
"""
    (src_dir / "backend.py").write_text(backend_content, encoding="utf-8")

    # Tests directory
    tests_dir = project_dir / "tests"
    tests_dir.mkdir()
    (tests_dir / "__init__.py").write_text("", encoding="utf-8")

    test_content = f"""\
\"\"\"Tests for {project_name}.\"\"\"

from {module_name}.backend import {class_name}


def test_backend_name():
    backend = {class_name}()
    assert backend.name == "{module_name}"


def test_supported_tasks():
    backend = {class_name}()
    assert len(backend.supported_tasks) > 0


def test_check_requirements():
    backend = {class_name}()
    assert backend.check_requirements() is True
"""
    (tests_dir / f"test_{module_name}.py").write_text(test_content, encoding="utf-8")

    # README.md
    readme_content = f"""\
# {project_name}

A ForgeML plugin providing the `{module_name}` backend.

## Installation

```bash
pip install {project_name}
```

## Activation

After installation, activate the plugin:

```bash
forge plugin activate {module_name}
```

## Usage

Once activated, use the backend in your ForgeML config:

```yaml
backend: {module_name}
```
"""
    (project_dir / "README.md").write_text(readme_content, encoding="utf-8")

    return project_dir
