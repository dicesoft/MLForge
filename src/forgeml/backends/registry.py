"""Backend registry — discover and instantiate training backends."""

from __future__ import annotations

import importlib
import logging
import pkgutil
from typing import TYPE_CHECKING

from forgeml.exceptions import BackendError

if TYPE_CHECKING:
    from forgeml.backends.base import BaseBackend

logger = logging.getLogger(__name__)

_REGISTRY: dict[str, type[BaseBackend]] = {}


def _build_extra_map() -> dict[str, str]:
    """Build backend-name -> pip-extra-name map from registered backend classes.

    Uses the ``extra_name`` class variable on each backend. Falls back to the
    backend's registered name if ``extra_name`` is empty.
    """
    result: dict[str, str] = {}
    for name, cls in _REGISTRY.items():
        extra = getattr(cls, "extra_name", "") or name
        result[name] = extra
    return result


def _build_modality_priority() -> dict[str, list[str]]:
    """Build modality -> priority-ordered backend list from registered backends.

    Uses the ``priority`` class variable (lower = higher priority) and groups
    backends by their modality, derived from ``supported_tasks``.
    """
    modality_backends: dict[str, list[tuple[int, str]]] = {}
    for name, cls in _REGISTRY.items():
        try:
            instance = cls()
            tasks = instance.supported_tasks
        except Exception:
            continue
        priority = getattr(cls, "priority", 100)
        # Determine modality from the first supported task
        for task in tasks:
            modality = task.split("/")[0] if "/" in task else ""
            if modality:
                if modality not in modality_backends:
                    modality_backends[modality] = []
                if (priority, name) not in modality_backends[modality]:
                    modality_backends[modality].append((priority, name))
                break

    # Sort by priority within each modality
    return {
        modality: [name for _, name in sorted(backends)]
        for modality, backends in modality_backends.items()
    }


def register_backend(name: str, backend_cls: type[BaseBackend]) -> None:
    """Register a backend class by name.

    Args:
        name: Backend identifier (e.g., "unsloth", "trl").
        backend_cls: The backend class to register.
    """
    _REGISTRY[name] = backend_cls


def get_backend(name: str) -> BaseBackend:
    """Get and instantiate a backend by name.

    Checks requirements before returning the instance.

    Args:
        name: Backend identifier.

    Returns:
        An instantiated backend.

    Raises:
        BackendError: If the backend is not registered or requirements are not met.
    """
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY.keys())) or "(none)"
        # Check if this is an installed but not activated plugin
        try:
            from forgeml.plugins import discover_plugins

            plugins = discover_plugins()
            plugin_names = {p.name for p in plugins}
            if name in plugin_names:
                activated = [p for p in plugins if p.name == name and p.activated]
                if activated:
                    raise BackendError(
                        f"Backend '{name}' is activated as a plugin but failed to load. "
                        f"Check: forge plugin info {name}"
                    )
                raise BackendError(
                    f"Backend '{name}' is installed as a plugin but not activated. "
                    f"Activate it with: forge plugin activate {name}"
                )
        except BackendError:
            raise
        except Exception:
            pass
        raise BackendError(f"Unknown backend: '{name}'. Available backends: {available}")

    backend_cls = _REGISTRY[name]
    instance = backend_cls()

    if not instance.check_requirements():
        extra_map = _build_extra_map()
        extra = extra_map.get(name, name)
        raise BackendError(
            f"Backend '{name}' requirements not met. "
            f"Install the required packages: pip install 'forgeml\\[{extra}]'"
        )

    return instance


def get_for_task(task_type: str) -> BaseBackend:
    """Find and return an available backend for a given task type.

    Tries each registered backend in modality-aware priority order.
    Backends matching the task's modality priority list are tried first,
    then any remaining registered backends.

    Args:
        task_type: Task type string (e.g., "text/chat").

    Returns:
        An instantiated backend that supports the task.

    Raises:
        BackendError: If no available backend supports the task.
    """
    modality = task_type.split("/")[0] if "/" in task_type else ""
    modality_priority = _build_modality_priority()
    priority = modality_priority.get(modality, [])

    # Build candidate list: priority backends first, then others
    candidates = [n for n in priority if n in _REGISTRY]
    candidates.extend(n for n in _REGISTRY if n not in priority)

    for name in candidates:
        backend_cls = _REGISTRY[name]
        instance = backend_cls()
        if task_type in instance.supported_tasks and instance.check_requirements():
            return instance

    available = ", ".join(sorted(_REGISTRY.keys())) or "(none)"
    # Task-specific install hints (escape Rich markup brackets with backslash)
    _hints: dict[str, str] = {
        "vision/classification": "pip install 'forgeml\\[vision]'",
        "vision/object_detection": "pip install 'forgeml\\[ultralytics]'",
        "vision/generation": "pip install 'forgeml\\[diffusion]'",
        "text/embedding": "pip install 'forgeml\\[embeddings]'",
        "audio/asr": "pip install 'forgeml\\[audio]'",
        "audio/classification": "pip install 'forgeml\\[audio]'",
        "multimodal/vlm": "pip install 'forgeml\\[multimodal]'",
        "tabular/classification": "pip install 'forgeml\\[tabular]'",
        "tabular/regression": "pip install 'forgeml\\[tabular]'",
        "tabular/timeseries": "pip install 'forgeml\\[timeseries]'",
    }
    hint = _hints.get(task_type, "pip install 'forgeml\\[trl]' or pip install 'forgeml\\[unsloth]'")
    raise BackendError(
        f"No available backend supports task type '{task_type}'. "
        f"Registered backends: {available}. "
        f"Install a backend: {hint}"
    )


def list_backends() -> list[dict[str, object]]:
    """List all registered backends with their availability status.

    Returns:
        List of dicts with name, available, and supported_tasks.
    """
    result = []
    for name, backend_cls in sorted(_REGISTRY.items()):
        instance = backend_cls()
        result.append(
            {
                "name": name,
                "available": instance.check_requirements(),
                "supported_tasks": instance.supported_tasks,
            }
        )
    return result


def registered_backend_names() -> set[str]:
    """Return the set of all registered backend names.

    Returns:
        Set of registered backend name strings.
    """
    return set(_REGISTRY.keys())


def get_extra_name(backend_name: str) -> str:
    """Get the pip extra name for a backend.

    Uses the backend's ``extra_name`` class attribute. Falls back to the
    backend's registered name if ``extra_name`` is not set.

    Args:
        backend_name: Registered backend name.

    Returns:
        The pip extra name string.
    """
    cls = _REGISTRY.get(backend_name)
    if cls is None:
        return backend_name
    return getattr(cls, "extra_name", "") or backend_name


def _discover_backends() -> None:
    """Auto-discover and register built-in backends.

    Uses pkgutil.iter_modules() to find all modules in the backends package,
    then imports each one. Backend modules are expected to call
    register_backend() when imported.

    If a module was already imported (cached in sys.modules), we re-trigger
    registration by looking for a ``_REGISTER`` list of ``(name, cls)`` tuples,
    or by re-importing the module. Modules that fail to import (e.g., due to
    missing optional dependencies) are skipped with a debug log.
    """
    import sys

    import forgeml.backends as backends_pkg

    pkg_path = backends_pkg.__path__
    pkg_name = backends_pkg.__name__

    # Modules that are not backends (infrastructure modules)
    skip_modules = {
        "base",
        "registry",
        "callbacks",
        "result",
        "rich_callback",
        "progress",
        "__init__",
    }

    for finder, module_name, is_pkg in pkgutil.iter_modules(pkg_path):
        if module_name in skip_modules or module_name.startswith("_"):
            continue
        full_name = f"{pkg_name}.{module_name}"
        try:
            mod = sys.modules.get(full_name)
            if mod is None:
                importlib.import_module(full_name)
            else:
                # Module already imported — re-register its backends.
                # Backend modules define classes that call register_backend()
                # at module level. Since re-importing won't re-execute that
                # code, we inspect the module for BaseBackend subclasses.
                from forgeml.backends.base import BaseBackend

                for attr_name in dir(mod):
                    attr = getattr(mod, attr_name, None)
                    if (
                        isinstance(attr, type)
                        and issubclass(attr, BaseBackend)
                        and attr is not BaseBackend
                        and hasattr(attr, "name")
                        and not getattr(attr, "__abstractmethods__", set())
                    ):
                        try:
                            instance = attr()
                            register_backend(instance.name, attr)
                        except Exception:
                            pass
            logger.debug("Auto-discovered backend module: %s", full_name)
        except Exception as exc:
            logger.debug("Skipping backend module %s (import failed: %s)", full_name, exc)


def _load_activated_plugins() -> None:
    """Load activated plugins into the registry.

    Delegates to the plugins module which manages activation state
    and entry point loading. Only explicitly activated plugins are loaded.
    """
    try:
        from forgeml.plugins import load_activated_plugins

        load_activated_plugins()
    except Exception as exc:
        logger.debug("Plugin loading failed: %s", exc)


def _clear_registry() -> None:
    """Clear the registry. For testing only."""
    _REGISTRY.clear()


# Auto-discover on import
_discover_backends()

# Load activated plugins (after built-in discovery)
_load_activated_plugins()
