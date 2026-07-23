import numpy as np

from ecg_image_classifier.metrics import evaluate_scores, select_f1_thresholds


def test_threshold_selection_and_metrics_shapes():
    targets = np.asarray([[1, 0], [1, 1], [0, 1], [0, 0]], dtype=np.uint8)
    scores = np.asarray(
        [[0.9, 0.1], [0.8, 0.8], [0.2, 0.9], [0.1, 0.2]],
        dtype=np.float32,
    )
    thresholds = select_f1_thresholds(targets, scores)
    aggregate, per_class = evaluate_scores(
        targets,
        scores,
        thresholds,
        ("A", "B"),
    )
    assert thresholds.shape == (2,)
    assert aggregate["macro_f1"] == 1.0
    assert len(per_class) == 2

