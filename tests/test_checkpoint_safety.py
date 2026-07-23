from __future__ import annotations

import numpy as np
import pytest
import torch

from ecg_image_classifier.model import _read_checkpoint


def test_safe_checkpoint_loads_without_trust(tmp_path) -> None:
    path = tmp_path / "safe.pth"
    torch.save({"model_state_dict": {"weight": torch.tensor([1.0, 2.0])}}, path)

    checkpoint = _read_checkpoint(path, trusted=False)

    assert torch.equal(
        checkpoint["model_state_dict"]["weight"], torch.tensor([1.0, 2.0])
    )


def test_legacy_numpy_checkpoint_requires_explicit_trust(tmp_path) -> None:
    path = tmp_path / "legacy.pth"
    torch.save(
        {
            "model_state_dict": {"weight": torch.tensor([1.0])},
            "thresholds": np.asarray([0.5], dtype=np.float64),
        },
        path,
    )

    with pytest.raises(ValueError, match="weights-only"):
        _read_checkpoint(path, trusted=False)

    checkpoint = _read_checkpoint(path, trusted=True)
    assert np.array_equal(checkpoint["thresholds"], np.asarray([0.5]))
