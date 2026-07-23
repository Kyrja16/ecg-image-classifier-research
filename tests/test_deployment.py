from pathlib import Path

from ecg_image_classifier.deployment import (
    DEFAULT_CHECKPOINT_FILENAME,
    DEFAULT_CHECKPOINT_SHA256,
    default_checkpoint_path,
)


def test_default_checkpoint_is_in_models_beside_application(tmp_path: Path) -> None:
    assert default_checkpoint_path(tmp_path) == (
        tmp_path.resolve() / "models" / DEFAULT_CHECKPOINT_FILENAME
    )


def test_release_checkpoint_hash_is_sha256() -> None:
    assert len(DEFAULT_CHECKPOINT_SHA256) == 64
    assert set(DEFAULT_CHECKPOINT_SHA256) <= set("0123456789ABCDEF")
