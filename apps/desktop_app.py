"""Minimal desktop research viewer without diagnostic or treatment claims."""

from __future__ import annotations

import argparse
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageOps, ImageTk

from ecg_image_classifier.constants import RESEARCH_DISCLAIMER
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--trust-checkpoint", action="store_true")
    args = parser.parse_args()

    bundle = load_checkpoint(
        args.checkpoint,
        device=args.device,
        image_size=args.image_size,
        expected_sha256=args.expected_sha256,
        trusted=args.trust_checkpoint,
    )
    root = tk.Tk()
    ResearchViewer(root, bundle)
    root.mainloop()


if __name__ == "__main__":
    main()

