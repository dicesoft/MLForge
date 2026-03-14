# Plugins

ForgeML supports a plugin system for extending the toolkit with community-built backends and exporters.

## Using Plugins

### Install a Plugin

```bash
# Install from PyPI
forge plugin install my-backend

# Or use pip directly
pip install forgeml-plugin-my-backend
```

### Activate a Plugin

Plugins must be explicitly activated before they are loaded. This is a security measure -- plugins are never auto-loaded.

```bash
# Activate
forge plugin activate my_backend

# Deactivate
forge plugin deactivate my_backend
```

### List Plugins

```bash
# Show installed and activated plugins
forge plugin list

# Show details about a specific plugin
forge plugin info my_backend
```

### Uninstall

```bash
forge plugin uninstall my-backend
```

## Writing a Plugin

### Generate a Scaffold

```bash
forge plugin init my-backend
```

This creates a project structure:

```
forgeml-plugin-my-backend/
  pyproject.toml          # With entry point configuration
  src/
    my_backend/
      __init__.py
      backend.py          # Your backend implementation
  tests/
    __init__.py
    test_my_backend.py
  README.md
```

### Entry Point Configuration

The key is the entry point in `pyproject.toml`:

```toml
[project.entry-points."forgeml.backends"]
my_backend = "my_backend.backend:MyBackendBackend"
```

### Backend Implementation

Your backend must subclass `BaseBackend` (or a modality-specific subclass like `LLMBackend`):

```python
from forgeml.backends.base import LLMBackend

class MyBackendBackend(LLMBackend):
    extra_name = "my_backend"
    priority = 90  # Lower priority than built-in backends

    @property
    def name(self) -> str:
        return "my_backend"

    @property
    def supported_tasks(self) -> list[str]:
        return ["text/chat", "text/instruction"]

    def check_requirements(self) -> bool:
        # Check that your dependencies are installed
        try:
            import my_library
            return True
        except ImportError:
            return False

    def train(self, config, dataset, **kwargs):
        # Implement your training logic
        ...
```

### Required Methods

| Method | Purpose |
|--------|---------|
| `name` | Unique identifier for the backend |
| `supported_tasks` | List of task types this backend handles |
| `check_requirements()` | Return True if dependencies are available |
| `train()` | Execute training and return TrainResult |

### Publishing

Publish your plugin to PyPI:

```bash
cd forgeml-plugin-my-backend
pip install build
python -m build
twine upload dist/*
```

Users can then install it with:

```bash
forge plugin install my-backend
forge plugin activate my_backend
```

## Security

- Plugins are discovered via Python entry points but never auto-loaded
- Activation state is stored in `~/.forgeml/plugins.json`
- Plugin classes are validated before loading (must implement required interfaces)
- Only activated plugins are imported and registered
