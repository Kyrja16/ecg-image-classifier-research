"""MobileNetV2 construction and validated checkpoint loading."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision import models

from .constants import DEFAULT_CLASS_NAMES


@dataclass(frozen=True)
class ModelBundle:
    model: nn.Module
    class_names: tuple[str, ...]
    thresholds: np.ndarray
    image_size: int
    temperature: float
    device: torch.device
    checkpoint_sha256: str


def select_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(requested)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def build_mobilenet_v2(num_classes: int, *, pretrained: bool = False) -> nn.Module:
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def _read_checkpoint(path: Path, *, trusted: bool) -> dict:
    """Read a safe tensor checkpoint, with an explicit legacy-pickle fallback."""
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as safe_error:
        if not trusted:
            raise ValueError(
                "Checkpoint is not compatible with safe weights-only loading. "
                "Use only a verified legacy source and pass trusted=True "
                "(CLI: --trust-checkpoint) to allow pickle deserialization."
            ) from safe_error
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    if not isinstance(checkpoint, dict):
        raise ValueError("Unsupported checkpoint format")
    return checkpoint


def load_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: str = "auto",
    image_size: int = 256,
    expected_sha256: str | None = None,
    trusted: bool = False,
) -> ModelBundle:
    """Load a safe checkpoint, or a trusted legacy pickle when explicitly allowed."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    checksum = sha256_file(path)
    if expected_sha256 and checksum != expected_sha256.upper():
        raise ValueError(
            f"Checkpoint SHA-256 mismatch: expected {expected_sha256}, got {checksum}"
        )

    target_device = select_device(device)
    checkpoint = _read_checkpoint(path, trusted=trusted)
    if "model_state_dict" not in checkpoint:
        raise ValueError("Unsupported checkpoint format")

    class_names = tuple(checkpoint.get("class_names", DEFAULT_CLASS_NAMES))
    if not class_names or len(set(class_names)) != len(class_names):
        raise ValueError("Checkpoint class_names are empty or contain duplicates")

    raw_thresholds = checkpoint.get(
        "final_thresholds",
        checkpoint.get("optimal_thresholds", np.full(len(class_names), 0.5)),
    )
    thresholds = np.asarray(raw_thresholds, dtype=np.float32)
    if thresholds.shape != (len(class_names),):
        raise ValueError("Checkpoint threshold count does not match class_names")
    if not np.all(np.isfinite(thresholds)):
        raise ValueError("Checkpoint thresholds contain non-finite values")
    thresholds = np.clip(thresholds, 0.0, 1.0)

    temperature = float(checkpoint.get("temperature", 1.0))
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Checkpoint temperature must be a positive finite number")

    recovered_size = int(checkpoint.get("image_size", image_size))
    model = build_mobilenet_v2(len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval().to(target_device)
    return ModelBundle(
        model=model,
        class_names=class_names,
        thresholds=thresholds,
        image_size=recovered_size,
        temperature=temperature,
        device=target_device,
        checkpoint_sha256=checksum,
    )
