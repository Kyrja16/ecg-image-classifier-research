"""Compare checkpoints on exactly the same fixed manifest."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from evaluate import evaluate_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--images-root", required=True, type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/local/model_comparison.csv"),
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--trust-checkpoint", action="store_true")
    args = parser.parse_args()

    rows = []
    for checkpoint in args.checkpoints:
        aggregate, _ = evaluate_checkpoint(
            checkpoint,
            args.manifest,
            args.images_root,
            device=args.device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            trust_checkpoint=args.trust_checkpoint,
        )
        rows.append(aggregate)
    comparison = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(args.output, index=False)
    print(
        comparison[
            [
                "checkpoint",
                "macro_f1",
                "micro_f1",
                "macro_auroc",
                "macro_average_precision",
                "rows",
            ]
        ].to_string(index=False)
    )
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
