"""Single-image inference with transparent scores and thresholds."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .model import ModelBundle
from .preprocessing import open_rgb_image, preprocess_image


@dataclass(frozen=True)
class Prediction:
    code: str
    score: float
    threshold: float
    active: bool

    def to_dict(self) -> dict[str, str | float | bool]:
        return asdict(self)


def predict_image(
    bundle: ModelBundle,
    image_path: str | Path,
    *,
    top_k: int | None = 10,
    degrid: bool = False,
) -> list[Prediction]:
    image = open_rgb_image(image_path)
    batch = preprocess_image(image, bundle.image_size, degrid=degrid).to(bundle.device)
    with torch.inference_mode():
        logits = bundle.model(batch) / bundle.temperature
        scores = torch.sigmoid(logits).cpu().numpy()[0]

    order = np.argsort(-scores)
    if top_k is not None:
        order = order[: max(1, min(int(top_k), len(order)))]
    return [
        Prediction(
            code=bundle.class_names[index],
            score=float(scores[index]),
            threshold=float(bundle.thresholds[index]),
            active=bool(scores[index] >= bundle.thresholds[index]),
        )
        for index in order
    ]

