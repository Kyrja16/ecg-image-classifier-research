"""Train a MobileNetV2 model without touching the held-out test manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from ecg_image_classifier.augmentations import build_train_transform
from ecg_image_classifier.config import load_yaml, set_seed
from ecg_image_classifier.data import (
    ECGImageDataset,
    load_manifest,
    positive_class_weights,
    validate_image_paths,
)
from ecg_image_classifier.evaluation import collect_scores
from ecg_image_classifier.metrics import evaluate_scores, select_f1_thresholds
from ecg_image_classifier.model import build_mobilenet_v2, select_device
from ecg_image_classifier.preprocessing import build_eval_transform


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_rows = 0
    for images, targets in tqdm(loader, desc="train", leave=False):
        images = images.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach()) * images.shape[0]
        total_rows += images.shape[0]
    return total_loss / max(total_rows, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config = load_yaml(args.config)

    seed = int(config.get("seed", 42))
    set_seed(seed)
    image_size = int(config["image_size"])
    classes = tuple(config["classes"])
    if len(set(classes)) != len(classes):
        raise ValueError("Configured classes contain duplicates")

    data_config = config["data"]
    train_config = config["training"]
    output_config = config["output"]
    images_root = Path(data_config["images_root"])
    train_frame = load_manifest(
        data_config["train_manifest"],
        require_groups=True,
        classes=classes,
    )
    val_frame = load_manifest(
        data_config["val_manifest"],
        require_groups=True,
        classes=classes,
    )
    overlapping_groups = set(train_frame["group_id"]).intersection(val_frame["group_id"])
    if overlapping_groups:
        raise ValueError(
            f"Train and validation manifests share {len(overlapping_groups)} groups"
        )
    validate_image_paths(train_frame, images_root)
    validate_image_paths(val_frame, images_root)

    train_transform = build_train_transform(
        image_size,
        texture_dir=data_config.get("texture_dir"),
        texture_probability=float(train_config.get("texture_probability", 0.35)),
    )
    eval_transform = build_eval_transform(image_size)
    train_dataset = ECGImageDataset(
        train_frame,
        images_root,
        classes=classes,
        transform=train_transform,
    )
    val_dataset = ECGImageDataset(
        val_frame,
        images_root,
        classes=classes,
        transform=eval_transform,
    )

    batch_size = int(train_config.get("batch_size", 8))
    num_workers = int(train_config.get("num_workers", 0))
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = select_device(str(train_config.get("device", "auto")))
    model = build_mobilenet_v2(
        len(classes),
        pretrained=bool(train_config.get("pretrained", True)),
    ).to(device)
    pos_weight = positive_class_weights(
        train_frame,
        classes,
        maximum=float(train_config.get("max_pos_weight", 8.0)),
    ).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = AdamW(
        model.parameters(),
        lr=float(train_config.get("learning_rate", 3e-4)),
        weight_decay=float(train_config.get("weight_decay", 1e-5)),
    )
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.3, patience=1)

    output_dir = Path(output_config["directory"])
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / output_config.get("checkpoint_name", "best_model.pth")
    history_path = output_dir / "history.json"
    history: list[dict[str, float | int]] = []
    best_macro_f1 = -1.0
    stale_epochs = 0
    patience = int(train_config.get("patience", 4))

    for epoch in range(1, int(train_config.get("epochs", 20)) + 1):
        loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_targets, val_scores = collect_scores(
            model,
            val_loader,
            device,
            description=f"val {epoch}",
        )
        thresholds = select_f1_thresholds(val_targets, val_scores)
        aggregate, per_class = evaluate_scores(
            val_targets,
            val_scores,
            thresholds,
            classes,
        )
        macro_f1 = aggregate["macro_f1"]
        scheduler.step(macro_f1)
        record = {
            "epoch": epoch,
            "train_loss": loss,
            **aggregate,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(record)
        history_path.write_text(
            json.dumps(history, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(
            f"epoch={epoch} loss={loss:.5f} "
            f"val_macro_f1={macro_f1:.5f} val_macro_auroc={aggregate['macro_auroc']:.5f}"
        )

        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            stale_epochs = 0
            torch.save(
                {
                    "format_version": 2,
                    "model_state_dict": model.state_dict(),
                    "class_names": list(classes),
                    "final_thresholds": np.asarray(thresholds, dtype=np.float32),
                    "image_size": image_size,
                    "temperature": 1.0,
                    "epoch": epoch,
                    "best_val_f1": macro_f1,
                    "best_val_auc": aggregate["macro_auroc"],
                    "validation_metrics": aggregate,
                    "validation_per_class": per_class,
                    "training_config": config,
                },
                checkpoint_path,
            )
            print(f"saved {checkpoint_path}")
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                print(f"early stopping after {epoch} epochs")
                break

    print(
        "Training finished. Do not retune thresholds on the test manifest. "
        "Run scripts/evaluate.py once with the saved checkpoint."
    )


if __name__ == "__main__":
    main()

