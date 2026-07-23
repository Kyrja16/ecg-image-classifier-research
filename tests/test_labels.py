from ecg_image_classifier.constants import DEFAULT_CLASS_NAMES
from ecg_image_classifier.labels import normalize_labels, parse_label_value


def test_parse_list_and_csv_formats():
    assert parse_label_value("SR,NORM") == ["SR", "NORM"]
    assert parse_label_value("['AFIB', 'CRBBB']") == ["AFIB", "CRBBB"]


def test_known_aliases_are_normalized_in_class_order():
    assert normalize_labels(
        "SBRAD,CRBBB",
        DEFAULT_CLASS_NAMES,
    ) == ["SR", "RBBB", "SB"]


def test_unknown_labels_are_dropped_or_rejected():
    assert normalize_labels("SR,NOT_A_CLASS") == ["SR"]
    try:
        normalize_labels("SR,NOT_A_CLASS", reject_unknown=True)
    except ValueError as error:
        assert "NOT_A_CLASS" in str(error)
    else:
        raise AssertionError("reject_unknown=True must reject unknown labels")

