"""Helpers for recognizing filenames from the recovered legacy dataset."""

from __future__ import annotations

import hashlib
from pathlib import Path


def opaque_group(source: str, raw_group: str, salt: str) -> str:
    digest = hashlib.sha256(f"{salt}|{source}|{raw_group}".encode()).hexdigest()[:20]
    return f"{source}:{digest}"


def source_from_filename(filename: str) -> tuple[str, str]:
    stem = Path(filename).stem
    if stem.isdigit():
        return "ptbxl", stem
    if stem.startswith("chapman_"):
        return "chapman", stem.removeprefix("chapman_")
    if stem.startswith("physionet2020_"):
        return "physionet2020", stem.removeprefix("physionet2020_")
    raise ValueError(f"Unrecognized legacy filename: {filename}")

