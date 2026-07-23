import csv
from pathlib import Path

from ecg_image_classifier.inference import Prediction
from ecg_image_classifier.reporting import (
    ImagePredictionResult,
    spreadsheet_safe,
    write_batch_csv,
)


def test_spreadsheet_safe_neutralizes_formula_prefixes() -> None:
    assert spreadsheet_safe("=CMD()") == "'=CMD()"
    assert spreadsheet_safe("@name") == "'@name"
    assert spreadsheet_safe("ecg.png") == "ecg.png"


def test_write_batch_csv_uses_one_row_per_class(tmp_path: Path) -> None:
    result = ImagePredictionResult(
        image_path=Path("sample.png"),
        predictions=(
            Prediction(code="SR", score=0.75, threshold=0.5, active=True),
            Prediction(code="AFIB", score=0.25, threshold=0.6, active=False),
        ),
        elapsed_seconds=0.125,
    )
    output = write_batch_csv([result], tmp_path / "results.csv", checkpoint_sha256="ABC")
    with output.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))

    assert [row["code"] for row in rows] == ["SR", "AFIB"]
    assert rows[0]["above_threshold"] == "true"
    assert rows[1]["above_threshold"] == "false"
    assert {row["checkpoint_sha256"] for row in rows} == {"ABC"}
