"""Create source-aware group-disjoint train, validation and test manifests."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from ecg_image_classifier.data import load_manifest


def random_group_split(
    frame: pd.DataFrame,
    *,
    seed: int,
    val_size: float,
    test_size: float,
) -> dict[str, pd.DataFrame]:
    groups = frame["group_id"].nunique()
    if groups < 3:
        raise ValueError("Each source needs at least three groups for a three-way split")
    holdout_size = val_size + test_size
    first = GroupShuffleSplit(n_splits=1, test_size=holdout_size, random_state=seed)
    train_index, holdout_index = next(
        first.split(frame, groups=frame["group_id"])
    )
    train = frame.iloc[train_index]
    holdout = frame.iloc[holdout_index]

    relative_test = test_size / holdout_size
    second = GroupShuffleSplit(n_splits=1, test_size=relative_test, random_state=seed + 1)
    val_index, test_index = next(
        second.split(holdout, groups=holdout["group_id"])
    )
    return {
        "train": train,
        "val": holdout.iloc[val_index],
        "test": holdout.iloc[test_index],
    }


def assert_no_group_overlap(splits: dict[str, pd.DataFrame]) -> None:
    names = tuple(splits)
    for left_index, left_name in enumerate(names):
        left = set(splits[left_name]["group_id"])
        for right_name in names[left_index + 1 :]:
            overlap = left.intersection(splits[right_name]["group_id"])
            if overlap:
                raise AssertionError(
                    f"{left_name}/{right_name} share {len(overlap)} groups"
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument(
        "--require-patient-groups",
        action="store_true",
        help="Fail if any row has only record-level grouping.",
    )
    args = parser.parse_args()
    if args.val_size <= 0 or args.test_size <= 0:
        raise ValueError("val-size and test-size must be positive")
    if args.val_size + args.test_size >= 1:
        raise ValueError("val-size + test-size must be below 1")

    frame = load_manifest(args.manifest, require_groups=True)
    record_only = frame["group_kind"].ne("patient")
    if record_only.any():
        sources = ", ".join(sorted(frame.loc[record_only, "source"].unique()))
        message = (
            "Record-only grouping is present for: "
            f"{sources}. This is not proof of patient-level separation."
        )
        if args.require_patient_groups:
            raise ValueError(message)
        print(f"WARNING: {message}", file=sys.stderr)

    combined = {"train": [], "val": [], "test": []}
    for source, source_frame in frame.groupby("source", sort=True):
        official = source_frame["official_split"] if "official_split" in frame else None
        if official is not None and official.isin({"train", "val", "test"}).all():
            source_splits = {
                name: source_frame.loc[official.eq(name)]
                for name in combined
            }
        else:
            source_splits = random_group_split(
                source_frame,
                seed=args.seed,
                val_size=args.val_size,
                test_size=args.test_size,
            )
        for name, part in source_splits.items():
            combined[name].append(part.assign(split=name))

    splits = {
        name: pd.concat(parts, ignore_index=True).sort_values(
            ["source", "filename"]
        )
        for name, parts in combined.items()
    }
    assert_no_group_overlap(splits)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {"seed": args.seed, "splits": {}}
    for name, part in splits.items():
        output_path = args.output_dir / f"{name}.csv"
        part.to_csv(output_path, index=False)
        summary["splits"][name] = {
            "rows": len(part),
            "groups": int(part["group_id"].nunique()),
            "sources": {
                source: int(count)
                for source, count in part["source"].value_counts().sort_index().items()
            },
        }
        print(f"{name}: {len(part):,} rows, {part['group_id'].nunique():,} groups")

    with (args.output_dir / "split_summary.json").open("w", encoding="utf-8") as target:
        json.dump(summary, target, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

