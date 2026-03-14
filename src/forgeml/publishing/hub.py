"""HuggingFace Hub publishing — upload models with chunked upload + resume."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from forgeml.exceptions import PublishingError

logger = logging.getLogger(__name__)


def _get_hf_token() -> str:
    """Retrieve HuggingFace token from environment or cached login.

    Checks HF_TOKEN env var first, then falls back to the cached token
    from ``huggingface-cli login``.

    Returns:
        The HuggingFace API token.

    Raises:
        PublishingError: If no token is found.
    """
    token = os.environ.get("HF_TOKEN")
    if token:
        return token

    try:
        from huggingface_hub import HfFolder

        token = HfFolder.get_token()
        if token:
            return token
    except Exception:
        pass

    raise PublishingError(
        "No HuggingFace token found. Set HF_TOKEN environment variable "
        "or run 'huggingface-cli login'. Install with: pip install forgeml[hub]"
    )


def _validate_token(token: str) -> str:
    """Validate the HuggingFace token and return the username.

    Args:
        token: HuggingFace API token.

    Returns:
        The authenticated username.

    Raises:
        PublishingError: If the token is invalid or lacks write permissions.
    """
    try:
        from huggingface_hub import HfApi
    except ImportError:
        raise PublishingError(
            "huggingface-hub is required for publishing. Install with: pip install forgeml[hub]"
        ) from None

    api = HfApi(token=token)
    try:
        user_info = api.whoami()
    except Exception as exc:
        raise PublishingError(f"Invalid or expired HuggingFace token: {exc}") from None

    username = user_info.get("name")
    if not username:
        raise PublishingError("Could not determine username from HuggingFace token.")

    # Check for write access — fine-grained tokens may be read-only
    auth = user_info.get("auth", {})
    access_token_role = auth.get("accessToken", {}).get("role")
    if access_token_role == "read":
        raise PublishingError(
            "HuggingFace token has read-only access. A write token is required for publishing."
        )

    return username


def get_folder_stats(folder: Path) -> tuple[int, float]:
    """Count files and total size in a directory.

    Args:
        folder: Path to the directory.

    Returns:
        Tuple of (file_count, total_size_mb).
    """
    file_count = 0
    total_bytes = 0
    for p in folder.rglob("*"):
        if p.is_file():
            file_count += 1
            total_bytes += p.stat().st_size
    return file_count, total_bytes / (1024 * 1024)


def publish_to_hub(
    model_path: str | Path,
    repo_id: str | None = None,
    private: bool = False,
    commit_message: str = "Upload model via ForgeML",
    token: str | None = None,
) -> str:
    """Upload a model directory to the HuggingFace Hub.

    Uses ``HfApi.upload_folder()`` for chunked upload with resume support.

    Args:
        model_path: Path to the model directory to upload.
        repo_id: Repository ID (e.g. ``username/model-name``). If None,
            derives from the folder name and authenticated username.
        private: Whether to create a private repository.
        commit_message: Commit message for the upload.
        token: HuggingFace API token. If None, auto-detected.

    Returns:
        The URL of the published repository.

    Raises:
        PublishingError: If upload fails.
    """
    try:
        from huggingface_hub import HfApi
    except ImportError:
        raise PublishingError(
            "huggingface-hub is required for publishing. Install with: pip install forgeml[hub]"
        ) from None

    model_path = Path(model_path).resolve()
    if not model_path.is_dir():
        raise PublishingError(f"Model path is not a directory: {model_path}")

    # Resolve token
    if token is None:
        token = _get_hf_token()

    # Validate token and get username
    username = _validate_token(token)

    # Derive repo_id if not provided
    if repo_id is None:
        repo_id = f"{username}/{model_path.name}"
        logger.info("Derived repo_id: %s", repo_id)

    api = HfApi(token=token)

    # Create or get repo
    try:
        api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
    except Exception as exc:
        raise PublishingError(f"Failed to create repository '{repo_id}': {exc}") from None

    # Upload folder with chunked upload + resume
    try:
        api.upload_folder(
            folder_path=str(model_path),
            repo_id=repo_id,
            commit_message=commit_message,
        )
    except Exception as exc:
        raise PublishingError(
            f"Failed to upload model to '{repo_id}': {exc}. "
            "The upload supports resume — re-run the command to continue."
        ) from None

    url = f"https://huggingface.co/{repo_id}"
    logger.info("Model published to: %s", url)
    return url
