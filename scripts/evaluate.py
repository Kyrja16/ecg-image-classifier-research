"""Evaluate one checkpoint on a fixed, labelled manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from torch.utils.data import DataLoader

from ecg_image_classifier.data import (
    ECGImageDataset,
    load_manifest,
    validate_image_paths,
)
from ecg_image_classifier.evaluation import collect_scores
from ecg_image_classifier.metrics import evaluate_scores
from ecg_image_classifier.model import load_checkpoint


def evaluate_checkpoint(
    checkpoint: Path,
    manifest: Path,
    images_root: Path,
    *,
    device: str,
    batch_size: int,
    num_workers: int,
    trust_checkpoint: bool,
    expected_sha256: str | None = None,
) -> tuple[dict, list[dict]]:
    bundle = load_checkpoint(
        checkpoint,
        device=device,
        expected_sha256=expected_sha256,
        trusted=trust_checkpoint,
    )
    frame = load_manifest(manifest, require_groups=True, classes=bundle.class_names)
    validate_image_paths(frame, images_root)
    dataset = ECGImageDataset(
        frame,
        images_root,
        classes=bundle.class_names,
        image_size=bundle.image_size,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    targets, scores = collect_scores(
        bundle.model,
        loader,
        bundle.device,
        temperature=bundle.temperature,
    )
    aggregate, per_class = evaluate_scores(
        targets,
        scores,
        bundle.thresholds,
        bundle.class_names,
    )
    aggregate.update(
        {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": bundle.checkpoint_sha256,
            "manifest": str(manifest),
            "rows": len(frame),
            "groups": int(frame["group_id"].nunique()),
            "record_group_rows": int(frame["group_kind"].ne("patient").sum()),
        }
    )
    return aggregate, per_class


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--images-root", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/local/evaluation"))
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--trust-checkpoint", action="store_true")
    args = parser.parse_args()

    aggregate, per_class = evaluate_checkpoint(
        args.checkpoint,
        args.manifest,
        args.images_root,
        device=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        trust_checkpoint=args.trust_checkpoint,
        expected_sha256=args.expected_sha256,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(aggregate, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame(per_class).to_csv(args.output_dir / "per_class.csv", index=False)
    print(json.dumps(aggregate, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

