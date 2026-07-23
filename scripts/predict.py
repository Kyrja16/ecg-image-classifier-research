"""Print transparent JSON scores for one image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ecg_image_classifier.constants import RESEARCH_DISCLAIMER
from ecg_image_classifier.inference import predict_image
from ecg_image_classifier.model import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--degrid", action="store_true")
    parser.add_argument("--expected-sha256")
    parser.add_argument(
        "--trust-checkpoint",
        action="store_true",
        help="Allow pickle-based loading after verifying checkpoint provenance.",
    )
    args = parser.parse_args()

    bundle = load_checkpoint(
        args.checkpoint,
        device=args.device,
        image_size=args.image_size,
        expected_sha256=args.expected_sha256,
        trusted=args.trust_checkpoint,
    )
    predictions = predict_image(
        bundle,
        args.image,
        top_k=args.top_k,
        degrid=args.degrid,
    )
    result = {
        "disclaimer": RESEARCH_DISCLAIMER,
        "image": str(args.image),
        "checkpoint_sha256": bundle.checkpoint_sha256,
        "image_size": bundle.image_size,
        "predictions": [prediction.to_dict() for prediction in predictions],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

