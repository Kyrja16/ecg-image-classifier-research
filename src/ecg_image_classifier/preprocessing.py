"""Deterministic evaluation preprocessing and optional red-grid removal."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from torchvision import transforms


def open_rgb_image(path: str | Path) -> Image.Image:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    return image


def remove_red_grid(image: Image.Image) -> Image.Image:
    """Remove reddish pixels with inpainting.

    This transform can also remove useful red annotations or distort traces.
    It is intentionally opt-in and must be evaluated on a fixed test set.
    """
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("Install the 'photo' extra to enable red-grid removal") from exc

    rgb = np.asarray(image.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask_low = cv2.inRange(hsv, (0, 25, 50), (10, 255, 255))
    mask_high = cv2.inRange(hsv, (170, 25, 50), (180, 255, 255))
    mask = cv2.bitwise_or(mask_low, mask_high)
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        np.ones((3, 3), dtype=np.uint8),
        iterations=1,
    )
    cleaned = cv2.inpaint(bgr, mask, 3, cv2.INPAINT_TELEA)
    return Image.fromarray(cv2.cvtColor(cleaned, cv2.COLOR_BGR2RGB))


def build_eval_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )


def preprocess_image(
    image: Image.Image,
    image_size: int,
    *,
    degrid: bool = False,
):
    if degrid:
        image = remove_red_grid(image)
    return build_eval_transform(image_size)(image).unsqueeze(0)

