"""Shared batched inference used by validation and test scripts."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


def collect_scores(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    temperature: float = 1.0,
    description: str = "evaluate",
) -> tuple[np.ndarray, np.ndarray]:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    targets: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for batch in tqdm(loader, desc=description, leave=False):
            images, labels = batch[:2]
            logits = model(images.to(device)) / temperature
            scores.append(torch.sigmoid(logits).cpu().numpy())
            targets.append(labels.cpu().numpy())
    if not targets:
        raise ValueError("The evaluation manifest is empty")
    return np.concatenate(targets), np.concatenate(scores)

