"""Create local previews of the randomized photo augmentation pipeline."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torchvision.transforms.functional import to_pil_image

from ecg_image_classifier.augmentations import build_train_transform
from ecg_image_classifier.preprocessing import open_rgb_image


def denormalize(tensor: torch.Tensor) -> torch.Tensor:
    return (tensor * 0.5 + 0.5).clamp(0.0, 1.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--texture-dir", type=Path)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.count < 1:
        raise ValueError("count must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    image = open_rgb_image(args.image)
    transform = build_train_transform(
        args.image_size,
        texture_dir=args.texture_dir,
        texture_probability=0.6 if args.texture_dir else 0.0,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index in range(args.count):
        augmented = to_pil_image(denormalize(transform(image)))
        output = args.output_dir / f"variant_{index + 1:03d}.jpg"
        augmented.save(output, quality=92)
    print(f"Wrote {args.count} local variants to {args.output_dir}")


if __name__ == "__main__":
    main()
