"""Release layout and trusted default-checkpoint selection."""

from __future__ import annotations

import sys
from pathlib import Path

from .model import ModelBundle, load_checkpoint

DEFAULT_CHECKPOINT_FILENAME = "best_model_wo_aggr_errors.pth"
DEFAULT_CHECKPOINT_SHA256 = (
    "0E3D2314744CA61E44CA45E399F0134639FE343826BC896B69BBF8ED7AC56FE5"
)


def application_directory() -> Path:
    """Return the directory containing the EXE, or the repository when unfrozen."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def default_checkpoint_path(application_dir: str | Path | None = None) -> Path:
    """Return ``models/<known checkpoint>`` beside the executable."""
    root = (
        Path(application_dir).expanduser().resolve()
        if application_dir is not None
        else application_directory()
    )
    return root / "models" / DEFAULT_CHECKPOINT_FILENAME


def load_default_checkpoint(
    *,
    device: str = "auto",
    image_size: int = 256,
    application_dir: str | Path | None = None,
) -> ModelBundle:
    """Load the release checkpoint only after verifying its pinned SHA-256."""
    return load_checkpoint(
        default_checkpoint_path(application_dir),
        device=device,
        image_size=image_size,
        expected_sha256=DEFAULT_CHECKPOINT_SHA256,
        trusted=False,
    )
