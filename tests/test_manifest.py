from pathlib import Path

import pandas as pd

from ecg_image_classifier.data import load_manifest


def test_manifest_requires_group_columns(tmp_path: Path):
    path = tmp_path / "manifest.csv"
    pd.DataFrame(
        [
            {
                "filename": "one.png",
                "labels": "SBRAD",
                "group_id": "demo:one",
                "source": "demo",
                "group_kind": "patient",
            }
        ]
    ).to_csv(path, index=False)
    frame = load_manifest(path, require_groups=True)
    assert frame.loc[0, "labels"] == "SR,SB"

