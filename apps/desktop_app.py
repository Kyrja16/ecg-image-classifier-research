"""Minimal desktop research viewer without diagnostic or treatment claims."""

from __future__ import annotations

import argparse
import json
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageOps, ImageTk

from ecg_image_classifier.constants import RESEARCH_DISCLAIMER
from ecg_image_classifier.deployment import (
    DEFAULT_CHECKPOINT_SHA256,
    default_checkpoint_path,
    load_default_checkpoint,
)
from ecg_image_classifier.inference import predict_image
from ecg_image_classifier.model import load_checkpoint


class ResearchViewer:
    def __init__(self, root: tk.Tk, bundle):
        self.root = root
        self.bundle = bundle
        self.preview_reference = None
        root.title("ECG Image Classifier — Research Viewer")
        root.geometry("1080x720")

        warning = tk.Label(
            root,
            text=RESEARCH_DISCLAIMER,
            bg="#fff1cc",
            fg="#5c3b00",
            padx=12,
            pady=10,
            anchor="w",
        )
        warning.pack(fill="x")

        toolbar = ttk.Frame(root, padding=10)
        toolbar.pack(fill="x")
        self.open_button = ttk.Button(
            toolbar,
            text="Open ECG image",
            command=self.choose_image,
        )
        self.open_button.pack(side="left")
        ttk.Label(
            toolbar,
            text=(
                f"MobileNetV2 · {len(bundle.class_names)} codes · "
                f"{bundle.image_size}×{bundle.image_size} · {bundle.device.type.upper()}"
            ),
        ).pack(side="right")

        body = ttk.Panedwindow(root, orient="horizontal")
        body.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        preview_frame = ttk.LabelFrame(body, text="Input image", padding=8)
        score_frame = ttk.LabelFrame(body, text="Model scores", padding=8)
        body.add(preview_frame, weight=1)
        body.add(score_frame, weight=1)

        self.preview = ttk.Label(preview_frame, anchor="center")
        self.preview.pack(fill="both", expand=True)

        columns = ("code", "score", "threshold", "active")
        self.table = ttk.Treeview(score_frame, columns=columns, show="headings")
        self.table.heading("code", text="Code")
        self.table.heading("score", text="Score")
        self.table.heading("threshold", text="Threshold")
        self.table.heading("active", text="Above threshold")
        self.table.column("code", width=90, anchor="center")
        self.table.column("score", width=110, anchor="e")
        self.table.column("threshold", width=110, anchor="e")
        self.table.column("active", width=130, anchor="center")
        scrollbar = ttk.Scrollbar(score_frame, command=self.table.yview)
        self.table.configure(yscrollcommand=scrollbar.set)
        self.table.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        self.status = tk.StringVar(value=f"Checkpoint SHA-256: {bundle.checkpoint_sha256}")
        ttk.Label(root, textvariable=self.status, padding=(10, 2)).pack(fill="x")

    def choose_image(self) -> None:
        selected = filedialog.askopenfilename(
            title="Select an ECG image",
            filetypes=[
                ("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )
        if not selected:
            return
        self.show_preview(Path(selected))
        self.open_button.configure(state="disabled")
        self.status.set("Calculating research scores…")
        threading.Thread(
            target=self.run_prediction,
            args=(Path(selected),),
            daemon=True,
        ).start()

    def show_preview(self, path: Path) -> None:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((500, 560), Image.Resampling.LANCZOS)
        self.preview_reference = ImageTk.PhotoImage(image)
        self.preview.configure(image=self.preview_reference)

    def run_prediction(self, path: Path) -> None:
        try:
            predictions = predict_image(
                self.bundle,
                path,
                top_k=len(self.bundle.class_names),
            )
            self.root.after(0, self.show_predictions, predictions)
        except Exception as exc:  # UI boundary
            self.root.after(0, self.show_error, str(exc))

    def show_predictions(self, predictions) -> None:
        for item in self.table.get_children():
            self.table.delete(item)
        for prediction in predictions:
            self.table.insert(
                "",
                "end",
                values=(
                    prediction.code,
                    f"{prediction.score:.4f}",
                    f"{prediction.threshold:.4f}",
                    "yes" if prediction.active else "no",
                ),
            )
        active = sum(prediction.active for prediction in predictions)
        self.status.set(
            f"{active} codes are above their stored thresholds. "
            "This is not a diagnosis."
        )
        self.open_button.configure(state="normal")

    def show_error(self, message: str) -> None:
        self.open_button.configure(state="normal")
        self.status.set("Prediction failed")
        messagebox.showerror("Error", message)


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
        help="load the model, process one image and exit without opening the GUI",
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


def run_smoke_test(bundle, image_path: Path, output_path: Path | None) -> int:
    try:
        predictions = predict_image(bundle, image_path, top_k=5)
        result = {
            "ok": True,
            "image": str(image_path.resolve()),
            "checkpoint_sha256": bundle.checkpoint_sha256,
            "image_size": bundle.image_size,
            "predictions": [prediction.to_dict() for prediction in predictions],
            "disclaimer": RESEARCH_DISCLAIMER,
        }
        exit_code = 0
    except Exception as exc:
        result = {"ok": False, "image": str(image_path), "error": str(exc)}
        exit_code = 3
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return exit_code


def show_startup_error(message: str) -> None:
    root = tk.Tk()
    root.withdraw()
    messagebox.showerror(
        "ECG Image Classifier — startup error",
        f"{message}\n\nExpected model location:\n{default_checkpoint_path()}",
        parent=root,
    )
    root.destroy()


def main() -> int:
    args = build_parser().parse_args()
    try:
        bundle = load_selected_checkpoint(args)
    except Exception as exc:
        if args.smoke_test is not None:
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
        return run_smoke_test(bundle, args.smoke_test, args.smoke_output)

    root = tk.Tk()
    ResearchViewer(root, bundle)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
