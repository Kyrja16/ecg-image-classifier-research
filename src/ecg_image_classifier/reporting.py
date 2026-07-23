"""Privacy-conscious local research exports."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .inference import Prediction


@dataclass(frozen=True)
class ImagePredictionResult:
    """Inference result for one local image."""

    image_path: Path
    predictions: tuple[Prediction, ...]
    elapsed_seconds: float
    error: str | None = None

    @property
    def active_codes(self) -> tuple[str, ...]:
        return tuple(item.code for item in self.predictions if item.active)


def spreadsheet_safe(value: object) -> str:
    """Prevent CSV fields from being interpreted as spreadsheet formulas."""
    text = str(value)
    if text.startswith(("=", "+", "-", "@")):
        return f"'{text}"
    return text


def write_batch_csv(
    results: Iterable[ImagePredictionResult],
    output_path: str | Path,
    *,
    checkpoint_sha256: str,
) -> Path:
    """Write one transparent score row per image and class."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        "source_file",
        "status",
        "code",
        "score",
        "threshold",
        "above_threshold",
        "elapsed_seconds",
        "checkpoint_sha256",
        "error",
    )
    with destination.open("w", newline="", encoding="utf-8-sig") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            filename = spreadsheet_safe(result.image_path.name)
            if result.error:
                writer.writerow(
                    {
                        "source_file": filename,
                        "status": "error",
                        "checkpoint_sha256": checkpoint_sha256,
                        "error": spreadsheet_safe(result.error),
                    }
                )
                continue
            for prediction in result.predictions:
                writer.writerow(
                    {
                        "source_file": filename,
                        "status": "processed",
                        "code": prediction.code,
                        "score": f"{prediction.score:.8f}",
                        "threshold": f"{prediction.threshold:.8f}",
                        "above_threshold": str(prediction.active).lower(),
                        "elapsed_seconds": f"{result.elapsed_seconds:.4f}",
                        "checkpoint_sha256": checkpoint_sha256,
                        "error": "",
                    }
                )
    return destination
