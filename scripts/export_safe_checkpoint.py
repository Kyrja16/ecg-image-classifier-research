"""Convert a trusted legacy checkpoint into a weights-only-loadable release."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from ecg_image_classifier.constants import DEFAULT_CLASS_NAMES
from ecg_image_classifier.model import sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected-source-sha256")
    parser.add_argument("--trust-source", action="store_true")
    return parser.parse_args()


def scalar(checkpoint: dict, key: str, default: float) -> float:
    return float(checkpoint.get(key, default))


def main() -> None:
    args = parse_args()
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if source == output:
        raise ValueError("Source and output paths must be different")
    if not args.trust_source:
        raise ValueError(
            "Legacy checkpoint loading requires --trust-source after source verification"
        )

    source_hash = sha256_file(source)
    if args.expected_source_sha256:
        expected = args.expected_source_sha256.upper()
        if source_hash != expected:
            raise ValueError(
                f"Source SHA-256 mismatch: expected {expected}, got {source_hash}"
            )

    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Unsupported source checkpoint")

    class_names = [str(code) for code in checkpoint.get("class_names", DEFAULT_CLASS_NAMES)]
    thresholds = np.asarray(
        checkpoint.get(
            "final_thresholds",
            checkpoint.get("optimal_thresholds", np.full(len(class_names), 0.5)),
        ),
        dtype=np.float32,
    )
    if thresholds.shape != (len(class_names),):
        raise ValueError("Threshold count does not match class names")

    state_dict = OrderedDict(
        (str(name), tensor.detach().cpu().contiguous())
        for name, tensor in checkpoint["model_state_dict"].items()
    )
    release = {
        "format_version": 2,
        "format_name": "ecg-image-classifier-safe-checkpoint",
        "architecture": "mobilenet_v2",
        "model_state_dict": state_dict,
        "class_names": class_names,
        "final_thresholds": torch.from_numpy(thresholds.copy()),
        "temperature": scalar(checkpoint, "temperature", 1.0),
        "image_size": int(checkpoint.get("image_size", 256)),
        "epoch": int(checkpoint.get("epoch", 0)),
        "best_val_auc": scalar(checkpoint, "best_val_auc", float("nan")),
        "best_val_f1": scalar(checkpoint, "best_val_f1", float("nan")),
        "avg_train_loss": scalar(checkpoint, "avg_train_loss", float("nan")),
        "avg_val_loss": scalar(checkpoint, "avg_val_loss", float("nan")),
        "legacy_source_sha256": source_hash,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(release, output)
    validated = torch.load(output, map_location="cpu", weights_only=True)
    if validated.get("format_version") != 2:
        raise RuntimeError("Safe checkpoint verification failed")

    print(f"Source SHA-256: {source_hash}")
    print(f"Release SHA-256: {sha256_file(output)}")
    print(f"Release checkpoint: {output}")


if __name__ == "__main__":
    main()
