"""Entry point for the packaged ECG research viewer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ecg_image_classifier.constants import RESEARCH_DISCLAIMER
from ecg_image_classifier.deployment import (
    DEFAULT_CHECKPOINT_SHA256,
    default_checkpoint_path,
    load_default_checkpoint,
)
from ecg_image_classifier.inference import predict_image
from ecg_image_classifier.model import load_checkpoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="override the verified models/best_model_wo_aggr_errors.pth release file",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--trust-checkpoint", action="store_true")
    parser.add_argument(
        "--smoke-test",
        type=Path,
        metavar="IMAGE",
        help="process one image and exit without opening the GUI",
    )
    parser.add_argument(
        "--smoke-batch",
        nargs="+",
        type=Path,
        metavar="IMAGE",
        help="process several images and exit without opening the GUI",
    )
    parser.add_argument(
        "--smoke-output",
        type=Path,
        help="write smoke-test results as JSON",
    )
    return parser


def load_selected_checkpoint(args):
    if args.checkpoint is None:
        if args.expected_sha256 and args.expected_sha256.upper() != DEFAULT_CHECKPOINT_SHA256:
            raise ValueError(
                "--expected-sha256 cannot replace the pinned hash of the release model"
            )
        return load_default_checkpoint(device=args.device, image_size=args.image_size)
    return load_checkpoint(
        args.checkpoint,
        device=args.device,
        image_size=args.image_size,
        expected_sha256=args.expected_sha256,
        trusted=args.trust_checkpoint,
    )


def prediction_payload(bundle, image_path: Path) -> dict:
    predictions = predict_image(bundle, image_path, top_k=len(bundle.class_names))
    return {
        "ok": True,
        "image": str(image_path.resolve()),
        "checkpoint_sha256": bundle.checkpoint_sha256,
        "image_size": bundle.image_size,
        "predictions": [prediction.to_dict() for prediction in predictions],
        "disclaimer": RESEARCH_DISCLAIMER,
    }


def run_smoke_test(bundle, image_paths: list[Path], output_path: Path | None) -> int:
    results = []
    exit_code = 0
    for image_path in image_paths:
        try:
            results.append(prediction_payload(bundle, image_path))
        except Exception as exc:
            results.append({"ok": False, "image": str(image_path), "error": str(exc)})
            exit_code = 3
    payload = results[0] if len(results) == 1 else {"ok": exit_code == 0, "results": results}
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return exit_code


def show_startup_error(message: str) -> None:
    from PySide6.QtWidgets import QApplication, QMessageBox

    app = QApplication.instance() or QApplication([])
    QMessageBox.critical(
        None,
        "ECG Image Classifier — ошибка запуска",
        f"{message}\n\nОжидаемая модель:\n{default_checkpoint_path()}",
    )
    if QApplication.instance() is app:
        app.quit()


def main() -> int:
    args = build_parser().parse_args()
    if args.smoke_test is not None and args.smoke_batch:
        raise SystemExit("--smoke-test and --smoke-batch cannot be used together")

    try:
        bundle = load_selected_checkpoint(args)
    except Exception as exc:
        smoke_requested = args.smoke_test is not None or bool(args.smoke_batch)
        if smoke_requested:
            if args.smoke_output is not None:
                args.smoke_output.parent.mkdir(parents=True, exist_ok=True)
                args.smoke_output.write_text(
                    json.dumps({"ok": False, "error": str(exc)}, indent=2),
                    encoding="utf-8",
                )
            return 2
        show_startup_error(str(exc))
        return 2

    if args.smoke_test is not None:
        return run_smoke_test(bundle, [args.smoke_test], args.smoke_output)
    if args.smoke_batch:
        return run_smoke_test(bundle, args.smoke_batch, args.smoke_output)

    from ecg_image_classifier.qt_desktop import run_desktop

    return run_desktop(bundle)


if __name__ == "__main__":
    raise SystemExit(main())
