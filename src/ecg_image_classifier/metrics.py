"""Multi-label threshold selection and fixed-threshold evaluation."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)


def select_f1_thresholds(
    targets: np.ndarray,
    scores: np.ndarray,
    *,
    minimum: float = 0.05,
    maximum: float = 0.95,
) -> np.ndarray:
    if targets.shape != scores.shape:
        raise ValueError("targets and scores must have identical shapes")
    thresholds = np.full(targets.shape[1], 0.5, dtype=np.float32)
    for index in range(targets.shape[1]):
        truth = targets[:, index].astype(int)
        if truth.sum() == 0:
            continue
        precision, recall, candidates = precision_recall_curve(truth, scores[:, index])
        if not len(candidates):
            continue
        f1 = 2 * precision[:-1] * recall[:-1] / (
            precision[:-1] + recall[:-1] + 1e-12
        )
        best = int(np.nanargmax(f1))
        thresholds[index] = np.clip(candidates[best], minimum, maximum)
    return thresholds


def evaluate_scores(
    targets: np.ndarray,
    scores: np.ndarray,
    thresholds: np.ndarray,
    class_names: Sequence[str],
) -> tuple[dict[str, float], list[dict[str, float | int | str]]]:
    if targets.shape != scores.shape:
        raise ValueError("targets and scores must have identical shapes")
    if thresholds.shape != (targets.shape[1],):
        raise ValueError("threshold count does not match score columns")
    predicted = (scores >= thresholds).astype(np.uint8)

    aggregate: dict[str, float] = {
        "macro_f1": float(
            f1_score(targets, predicted, average="macro", zero_division=0)
        ),
        "micro_f1": float(
            f1_score(targets, predicted, average="micro", zero_division=0)
        ),
        "macro_average_precision": float(
            average_precision_score(targets, scores, average="macro")
        ),
        "micro_average_precision": float(
            average_precision_score(targets, scores, average="micro")
        ),
    }
    valid_auc = [
        index
        for index in range(targets.shape[1])
        if np.unique(targets[:, index]).size == 2
    ]
    aggregate["macro_auroc"] = (
        float(roc_auc_score(targets[:, valid_auc], scores[:, valid_auc], average="macro"))
        if valid_auc
        else float("nan")
    )

    precision, recall, f1, support = precision_recall_fscore_support(
        targets,
        predicted,
        average=None,
        zero_division=0,
    )
    per_class = [
        {
            "class": class_names[index],
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
            "threshold": float(thresholds[index]),
        }
        for index in range(len(class_names))
    ]
    return aggregate, per_class

