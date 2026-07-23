"""Photo-style training augmentation for rendered ECG images."""

from __future__ import annotations

import io
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageOps
from torchvision import transforms


class RandomJpegCompression:
    def __init__(self, quality: tuple[int, int] = (45, 95), probability: float = 0.35):
        self.quality = quality
        self.probability = probability

    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() >= self.probability:
            return image
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=random.randint(*self.quality))
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            return compressed.convert("RGB")


class RandomPaperTexture:
    def __init__(self, texture_dir: str | Path | None, probability: float = 0.35):
        self.probability = probability
        directory = Path(texture_dir) if texture_dir else None
        self.paths = (
            sorted(
                path
                for path in directory.iterdir()
                if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
            if directory and directory.is_dir()
            else []
        )

    def __call__(self, image: Image.Image) -> Image.Image:
        if not self.paths or random.random() >= self.probability:
            return image
        with Image.open(random.choice(self.paths)) as source:
            texture = ImageOps.exif_transpose(source).convert("RGB")
        # Remove black labels, product marks and scanning blocks from a paper
        # texture. Repeating them would create an easy non-ECG shortcut.
        texture_array = np.asarray(texture).copy()
        dark_artifact = texture_array.mean(axis=2) < 55
        texture_array[dark_artifact] = 255
        texture = Image.fromarray(texture_array)
        texture = texture.resize(image.size, Image.Resampling.BICUBIC)
        texture = ImageEnhance.Contrast(texture).enhance(random.uniform(0.75, 1.25))
        if random.random() < 0.5:
            texture = texture.rotate(
                random.uniform(-2.0, 2.0),
                resample=Image.Resampling.BICUBIC,
                fillcolor=(255, 255, 255),
            )
        if random.random() < 0.35:
            return ImageChops.multiply(image, texture)
        return Image.blend(image, texture, alpha=random.uniform(0.10, 0.32))


class RandomProceduralECGGrid:
    """Draw a varied clean grid instead of memorizing one photographed sheet."""

    def __init__(self, probability: float = 0.45):
        self.probability = probability

    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() >= self.probability:
            return image
        width, height = image.size
        minor = max(4, int(min(width, height) * random.uniform(0.008, 0.015)))
        major = minor * 5
        minor_color = random.choice(
            ((249, 218, 222), (250, 225, 225), (245, 214, 220))
        )
        major_color = random.choice(
            ((235, 157, 169), (239, 175, 181), (229, 146, 160))
        )
        grid = Image.new("RGB", image.size, (255, 255, 255))
        draw = ImageDraw.Draw(grid)
        phase_x = random.randrange(minor)
        phase_y = random.randrange(minor)
        for x in range(phase_x, width, minor):
            is_major = ((x - phase_x) % major) == 0
            draw.line(
                (x, 0, x, height),
                fill=major_color if is_major else minor_color,
                width=2 if is_major else 1,
            )
        for y in range(phase_y, height, minor):
            is_major = ((y - phase_y) % major) == 0
            draw.line(
                (0, y, width, y),
                fill=major_color if is_major else minor_color,
                width=2 if is_major else 1,
            )
        opacity = random.uniform(0.45, 0.85)
        faded_grid = Image.blend(
            Image.new("RGB", image.size, (255, 255, 255)),
            grid,
            opacity,
        )
        return ImageChops.multiply(image, faded_grid)


def build_train_transform(
    image_size: int,
    *,
    texture_dir: str | Path | None = None,
    texture_probability: float = 0.35,
) -> transforms.Compose:
    """Build conservative transforms; no flips are used for ECG layouts."""
    return transforms.Compose(
        [
            RandomProceduralECGGrid(probability=0.45),
            RandomPaperTexture(texture_dir, texture_probability),
            transforms.RandomPerspective(
                distortion_scale=0.08,
                p=0.35,
                fill=255,
            ),
            transforms.RandomAffine(
                degrees=3,
                translate=(0.015, 0.015),
                scale=(0.97, 1.03),
                fill=255,
            ),
            transforms.Resize((image_size, image_size), antialias=True),
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))],
                p=0.15,
            ),
            transforms.ColorJitter(
                brightness=0.20,
                contrast=0.20,
                saturation=0.12,
                hue=0.02,
            ),
            RandomJpegCompression(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
