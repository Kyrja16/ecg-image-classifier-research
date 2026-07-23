"""Parsing and normalization of the recovered dataset-specific label codes."""

from __future__ import annotations

import ast
from collections.abc import Iterable

from .constants import DEFAULT_CLASS_NAMES

LABEL_SYNONYMS: dict[str, str | None] = {
    "LVOLT": "LVH",
    "SBRAD": "SB",
    "AFLT": "AFIB",
    "LNGQT": "QTIE",
    "NST_": "STTC",
    "CRBBB": "RBBB",
    "CLBBB": "LFBBB",
    "LMI": None,
    "DIG": None,
    "LPFB": None,
    "RAO/RAE": None,
    "RVH": None,
}

SINUS_EXPANDERS = frozenset({"SB", "STACH"})


def parse_label_value(value: object) -> list[str]:
    """Parse comma-separated labels or a serialized Python list safely."""
    if value is None:
        return []
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return []
    if text.startswith("[") and text.endswith("]"):
        parsed = ast.literal_eval(text)
        if not isinstance(parsed, (list, tuple, set)):
            raise ValueError("Serialized labels must be a list, tuple, or set")
        return [str(item).strip() for item in parsed if str(item).strip()]
    return [item.strip() for item in text.split(",") if item.strip()]


def normalize_labels(
    labels: object,
    classes: Iterable[str] = DEFAULT_CLASS_NAMES,
    *,
    reject_unknown: bool = False,
) -> list[str]:
    """Map known aliases and return unique labels in configured class order."""
    ordered_classes = tuple(classes)
    allowed = set(ordered_classes)
    normalized: set[str] = set()
    unknown: list[str] = []

    for raw in parse_label_value(labels):
        mapped = LABEL_SYNONYMS.get(raw, raw)
        if mapped is None:
            continue
        if mapped in allowed:
            normalized.add(mapped)
        else:
            unknown.append(raw)

    if normalized.intersection(SINUS_EXPANDERS) and "SR" in allowed:
        normalized.add("SR")
    if reject_unknown and unknown:
        raise ValueError(f"Unknown labels: {', '.join(sorted(set(unknown)))}")
    return [label for label in ordered_classes if label in normalized]


def encode_labels(labels: object, classes: Iterable[str]) -> list[float]:
    selected = set(normalize_labels(labels, classes))
    return [1.0 if label in selected else 0.0 for label in classes]

