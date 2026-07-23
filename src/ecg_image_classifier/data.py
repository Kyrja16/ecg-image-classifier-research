"""Manifest validation and a direct-on-disk multi-label image dataset."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .constants import DEFAULT_CLASS_NAMES
from .labels import encode_labels, normalize_labels
from .preprocessing import build_eval_transform, open_rgb_image

REQUIRED_COLUMNS = frozenset({"filename", "labels"})
GROUP_COLUMNS = frozenset({"group_id", "source", "group_kind"})


def load_manifest(
    path: str | Path,
    *,
    require_groups: bool = False,
    classes: Sequence[str] = DEFAULT_CLASS_NAMES,
) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {', '.join(sorted(missing))}")
    if require_groups:
        missing_groups = GROUP_COLUMNS.difference(frame.columns)
        if missing_groups:
            raise ValueError(
                f"Grouped manifest is missing columns: {', '.join(sorted(missing_groups))}"
            )
        if (frame["group_id"].str.strip() == "").any():
            raise ValueError("Manifest contains empty group_id values")
    if frame["filename"].duplicated().any():
        duplicate = frame.loc[frame["filename"].duplicated(), "filename"].iloc[0]
        raise ValueError(f"Duplicate filename in manifest: {duplicate}")

    frame = frame.copy()
    frame["labels"] = frame["labels"].map(
        lambda value: ",".join(normalize_labels(value, classes))
    )
    if (frame["labels"] == "").any():
        count = int((frame["labels"] == "").sum())
        raise ValueError(f"{count} manifest rows have no supported labels")
    return frame


def validate_image_paths(frame: pd.DataFrame, images_root: str | Path) -> None:
    root = Path(images_root)
    missing = [
        filename
        for filename in frame["filename"]
        if not (root / Path(filename)).is_file()
    ]
    if missing:
        preview = ", ".join(missing[:5])
        raise FileNotFoundError(f"{len(missing)} images are missing; first: {preview}")


class ECGImageDataset(Dataset):
    def __init__(
        self,
        manifest: str | Path | pd.DataFrame,
        images_root: str | Path,
        *,
        classes: Sequence[str] = DEFAULT_CLASS_NAMES,
        transform=None,
        image_size: int = 256,
        return_filename: bool = False,
    ):
        self.classes = tuple(classes)
        self.frame = (
            load_manifest(manifest, classes=self.classes)
            if not isinstance(manifest, pd.DataFrame)
            else manifest.reset_index(drop=True).copy()
        )
        self.images_root = Path(images_root)
        self.transform = transform or build_eval_transform(image_size)
        self.return_filename = return_filename

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        image = open_rgb_image(self.images_root / Path(row["filename"]))
        tensor = self.transform(image)
        target = torch.tensor(
            encode_labels(row["labels"], self.classes),
            dtype=torch.float32,
        )
        if self.return_filename:
            return tensor, target, row["filename"]
        return tensor, target


def positive_class_weights(
    frame: pd.DataFrame,
    classes: Sequence[str],
    *,
    maximum: float = 8.0,
) -> torch.Tensor:
    counts = Counter(
        label
        for value in frame["labels"]
        for label in normalize_labels(value, classes)
    )
    total = len(frame)
    weights = []
    for label in classes:
        positive = counts[label]
        if positive == 0:
            weights.append(1.0)
        else:
            weights.append(min((total - positive) / positive, maximum))
    return torch.tensor(np.asarray(weights, dtype=np.float32))

