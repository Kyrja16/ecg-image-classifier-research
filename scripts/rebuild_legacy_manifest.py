"""Rebuild source/group provenance for the recovered 75,184-image manifest."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from ecg_image_classifier.constants import DEFAULT_CLASS_NAMES
from ecg_image_classifier.labels import normalize_labels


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-manifest", required=True, type=Path)
    parser.add_argument("--ptbxl-metadata", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--group-salt",
        default="ecg-image-classifier-local-v1",
        help="Local pseudonymization salt; change it for a published manifest.",
    )
    parser.add_argument(
        "--reject-unsupported",
        action="store_true",
        help="Fail instead of skipping rows with no labels in the configured 32 classes.",
    )
    args = parser.parse_args()

    images = pd.read_csv(args.image_manifest, dtype=str, keep_default_na=False)
    required = {"filename", "labels"}
    if not required.issubset(images.columns):
        raise ValueError(f"Image manifest must contain {sorted(required)}")
    if images["filename"].duplicated().any():
        raise ValueError("Image manifest contains duplicate filenames")

    ptbxl = pd.read_csv(args.ptbxl_metadata, dtype=str, keep_default_na=False)
    required_ptbxl = {"ecg_id", "patient_id"}
    if not required_ptbxl.issubset(ptbxl.columns):
        raise ValueError(f"PTB-XL metadata must contain {sorted(required_ptbxl)}")
    patient_by_ecg = dict(zip(ptbxl["ecg_id"], ptbxl["patient_id"], strict=False))
    fold_by_ecg = (
        dict(zip(ptbxl["ecg_id"], ptbxl["strat_fold"], strict=False))
        if "strat_fold" in ptbxl.columns
        else {}
    )

    rows: list[dict[str, str]] = []
    skipped_unsupported = 0
    for row in images.itertuples(index=False):
        filename = str(row.filename)
        source, record_id = source_from_filename(filename)
        if source == "ptbxl":
            raw_group = patient_by_ecg.get(record_id, "")
            if not raw_group:
                raise ValueError(f"PTB-XL patient_id missing for ecg_id={record_id}")
            group_kind = "patient"
            fold = fold_by_ecg.get(record_id, "")
            official_split = (
                "train"
                if fold and int(float(fold)) <= 8
                else "val"
                if fold and int(float(fold)) == 9
                else "test"
                if fold and int(float(fold)) == 10
                else ""
            )
        elif source == "chapman":
            raw_group = record_id
            group_kind = "patient"
            official_split = ""
        else:
            raw_group = record_id
            group_kind = "record"
            official_split = ""

        labels = normalize_labels(row.labels, DEFAULT_CLASS_NAMES)
        if not labels:
            if args.reject_unsupported:
                raise ValueError(f"No supported labels remain for {filename}")
            skipped_unsupported += 1
            continue
        rows.append(
            {
                "filename": filename,
                "labels": ",".join(labels),
                "group_id": opaque_group(source, raw_group, args.group_salt),
                "source": source,
                "group_kind": group_kind,
                "official_split": official_split,
            }
        )

    output = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(f"Wrote {len(output):,} rows to {args.output}")
    print(f"Skipped {skipped_unsupported:,} rows without a supported label")
    print(output.groupby(["source", "group_kind"]).size().to_string())


if __name__ == "__main__":
    main()
