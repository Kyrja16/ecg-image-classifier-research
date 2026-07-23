"""Render a 12-lead WFDB record into configurable ECG image layouts."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np

LEAD_ORDER = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")


def configure_grid(axis, duration: float, amplitude: float = 2.0) -> None:
    axis.set_xlim(0, duration)
    axis.set_ylim(-amplitude, amplitude)
    axis.set_xticks(np.arange(0, duration + 1e-9, 0.2))
    axis.set_xticks(np.arange(0, duration + 1e-9, 0.04), minor=True)
    axis.set_yticks(np.arange(-amplitude, amplitude + 1e-9, 0.5))
    axis.set_yticks(np.arange(-amplitude, amplitude + 1e-9, 0.1), minor=True)
    axis.grid(which="major", color="#e8a0a8", linewidth=0.45)
    axis.grid(which="minor", color="#f6d5d9", linewidth=0.25)
    axis.tick_params(which="both", left=False, bottom=False, labelleft=False, labelbottom=False)
    for spine in axis.spines.values():
        spine.set_visible(False)


def lead_lookup(signal: np.ndarray, names: list[str]) -> dict[str, np.ndarray]:
    available = {name: signal[:, index] for index, name in enumerate(names)}
    missing = [lead for lead in LEAD_ORDER if lead not in available]
    if missing:
        raise ValueError(f"WFDB record is missing leads: {', '.join(missing)}")
    return available


def render_record(
    record_path: Path,
    output_path: Path,
    *,
    layout: str,
    image_size: int,
    seed: int,
) -> None:
    try:
        import matplotlib.pyplot as plt
        import wfdb
    except ImportError as exc:
        raise RuntimeError("Install the 'render' extra to use this script") from exc

    random.seed(seed)
    record = wfdb.rdrecord(str(record_path))
    if record.p_signal is None:
        raise ValueError("WFDB record has no physical signal")
    fs = float(record.fs)
    leads = lead_lookup(np.asarray(record.p_signal), list(record.sig_name))
    dpi = 128
    figsize = (image_size / dpi, image_size / dpi)
    trace_width = random.uniform(0.65, 0.95)

    if layout == "stacked-12":
        duration = min(10.0, len(record.p_signal) / fs)
        figure, axes = plt.subplots(12, 1, figsize=figsize, dpi=dpi)
        for axis, lead in zip(axes, LEAD_ORDER, strict=True):
            samples = leads[lead][: int(duration * fs)]
            time = np.arange(len(samples)) / fs
            configure_grid(axis, duration)
            axis.plot(time, samples, color="#171717", linewidth=trace_width)
            axis.text(0.01, 0.82, lead, transform=axis.transAxes, fontsize=5)
    elif layout in {"standard-3x4", "standard-3x4-rhythm"}:
        columns = (
            ("I", "aVR", "V1", "V4"),
            ("II", "aVL", "V2", "V5"),
            ("III", "aVF", "V3", "V6"),
        )
        add_rhythm = layout.endswith("rhythm")
        rows = 4 if add_rhythm else 3
        height_ratios = [1, 1, 1, 0.8] if add_rhythm else None
        figure, axes = plt.subplots(
            rows,
            4,
            figsize=figsize,
            dpi=dpi,
            gridspec_kw={"height_ratios": height_ratios},
        )
        cell_duration = min(2.5, len(record.p_signal) / fs)
        for row, row_leads in enumerate(columns):
            for column, lead in enumerate(row_leads):
                axis = axes[row, column]
                samples = leads[lead][: int(cell_duration * fs)]
                time = np.arange(len(samples)) / fs
                configure_grid(axis, cell_duration)
                axis.plot(time, samples, color="#171717", linewidth=trace_width)
                axis.text(0.03, 0.82, lead, transform=axis.transAxes, fontsize=5)
        if add_rhythm:
            for axis in axes[3, :]:
                axis.remove()
            rhythm_axis = figure.add_subplot(4, 1, 4)
            duration = min(10.0, len(record.p_signal) / fs)
            samples = leads["II"][: int(duration * fs)]
            time = np.arange(len(samples)) / fs
            configure_grid(rhythm_axis, duration)
            rhythm_axis.plot(time, samples, color="#171717", linewidth=trace_width)
            rhythm_axis.text(0.01, 0.82, "II", transform=rhythm_axis.transAxes, fontsize=5)
    elif layout == "six-by-two":
        figure, axes = plt.subplots(6, 2, figsize=figsize, dpi=dpi)
        duration = min(5.0, len(record.p_signal) / fs)
        for axis, lead in zip(axes.flat, LEAD_ORDER, strict=True):
            samples = leads[lead][: int(duration * fs)]
            time = np.arange(len(samples)) / fs
            configure_grid(axis, duration)
            axis.plot(time, samples, color="#171717", linewidth=trace_width)
            axis.text(0.02, 0.82, lead, transform=axis.transAxes, fontsize=5)
    else:
        raise ValueError(f"Unsupported layout: {layout}")

    figure.patch.set_facecolor(random.choice(("#fffdf8", "#ffffff", "#fffaf7")))
    figure.subplots_adjust(left=0.015, right=0.995, top=0.99, bottom=0.015, wspace=0.02, hspace=0.04)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, facecolor=figure.get_facecolor())
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--record",
        required=True,
        type=Path,
        help="WFDB record path without .hea/.dat extension.",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--layout",
        choices=["stacked-12", "standard-3x4", "standard-3x4-rhythm", "six-by-two"],
        default="standard-3x4-rhythm",
    )
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    render_record(
        args.record,
        args.output,
        layout=args.layout,
        image_size=args.image_size,
        seed=args.seed,
    )
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

