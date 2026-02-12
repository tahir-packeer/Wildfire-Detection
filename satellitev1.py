#!/usr/bin/env python3
"""
MobileNetV2 Fire/No-Fire classifier (images only)

USAGE
-----
# 1) Test-only evaluation with a labeled folder (ImageFolder structure):
#    test_images/
#      Fire/      fire1.jpg fire2.jpg ...
#      No Fire/   nofire1.jpg nofire2.jpg ...
python satellitev1.py --test_dir ./test_images

# 2) Quick inference on a flat folder of images (no subfolders, unlabeled):
python satellitev1.py --infer_dir ./some_unlabeled_folder

# 3) Optional: train/eval with ImageFolder layout:
dataset/
  train/  Fire/  No Fire/
  val/    Fire/  No Fire/
  test/   Fire/  No Fire/

python satellitev1.py \
  --train_dir dataset/train \
  --val_dir   dataset/val \
  --test_dir  dataset/test \
  --epochs 10 --batch_size 32 --lr 1e-4
"""
import argparse
import os
from glob import glob
from typing import Tuple, cast
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim.adam import Adam  # Pylance-preferred import
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from PIL import Image

# For metrics & plots
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)

from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

# -------------------------------
# Model: MobileNetV2 classifier
# -------------------------------
class SatelliteFireClassifier(nn.Module):
    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        """
        MobileNetV2 backbone with a 2-class head (No Fire / Fire).
        """
        super().__init__()
        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = mobilenet_v2(weights=weights)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


# -------------------------------
# Transforms
# -------------------------------
def make_transforms(train: bool = False) -> transforms.Compose:
    # ImageNet-normalized 224x224 inputs
    t = [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
    # (Optional) light augments for training
    if train:
        t.insert(0, transforms.RandomHorizontalFlip(p=0.5))
    return transforms.Compose(t)


# -------------------------------
# Data loaders (training mode)
# -------------------------------
def make_loaders(train_dir: str, val_dir: str, test_dir: str, batch_size: int = 16):
    train_ds = datasets.ImageFolder(train_dir, transform=make_transforms(train=True))
    val_ds = datasets.ImageFolder(val_dir, transform=make_transforms(train=False))
    test_ds = datasets.ImageFolder(test_dir, transform=make_transforms(train=False))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    return train_loader, val_loader, test_loader, train_ds.classes  # class order


# -------------------------------
# Train one epoch / evaluate
# -------------------------------
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: Adam,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    running = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        running += loss.item()
    return running / max(1, len(loader))


def accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / max(1, total)


# -------------------------------
# Inference on a plain (unlabeled) folder
# -------------------------------
def infer_on_folder(
    model: nn.Module,
    folder: str,
    device: torch.device,
    class_names: Tuple[str, str] = ("No Fire", "Fire"),
) -> None:
    """
    Runs inference on all images in `folder` (no subfolders required).
    Prints prediction + probabilities for each image.
    """
    model.eval()
    tfm = make_transforms(train=False)

    # Accept common image extensions
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff", "*.webp")
    paths = []
    for e in exts:
        paths.extend(glob(os.path.join(folder, e)))
    paths.sort()

    if not paths:
        print(f"No images found in: {folder}")
        return

    print(f"Running inference on {len(paths)} images in '{folder}'...\n")

    with torch.no_grad():
        for p in paths:
            img = Image.open(p).convert("RGB")
            img_tensor = cast(torch.Tensor, tfm(img))  # Compose returns Tensor
            x = img_tensor.unsqueeze(0).to(device)  # [1, 3, 224, 224]
            logits = model(x)  # [1, 2]
            probs = torch.softmax(logits, dim=1)[0]  # [2]
            idx = int(torch.argmax(probs).item())
            print(
                f"{os.path.basename(p)} → Predicted: {class_names[idx]} | "
                f"Probabilities: No Fire={probs[0].item():.3f}, Fire={probs[1].item():.3f}"
            )


# -------------------------------
# Metrics & plots helper (for labeled test loader)
# -------------------------------
def metrics_and_plots(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    class_names: list[str],
    save_prefix: str,
) -> None:
    model.eval()
    y_true, y_pred, y_prob = [], [], []
    # Determine index of "Fire" class for proper ROC (if present)
    fire_idx = class_names.index("Fire") if "Fire" in class_names else 1

    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            logits = model(x)
            probs = torch.softmax(logits, dim=1).cpu().numpy()  # [B, C]
            preds = probs.argmax(axis=1)  # [B]
            y_true.extend(y.cpu().numpy().tolist())
            y_pred.extend(preds.tolist())
            y_prob.extend(probs[:, fire_idx].tolist())  # P(Fire)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)

    acc = (y_true == y_pred).mean()
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    print(f"\n=== Image Test Metrics ===")
    print(f"Accuracy: {acc:.4f}")
    print(
        f"ROC-AUC : {auc:.4f}" if np.isfinite(auc) else "ROC-AUC : N/A (single class)"
    )

    print(
        "\nClassification report:\n",
        classification_report(y_true, y_pred, target_names=list(class_names)),
    )

    reports_dir = Path("./reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    plt.figure(figsize=(4.8, 4.3))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Oranges",
        xticklabels=list(class_names),
        yticklabels=list(class_names),
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Satellite Model - Confusion Matrix")
    cm_path = reports_dir / f"{save_prefix}_confusion_matrix.png"
    plt.tight_layout()
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"Saved: {cm_path}")

    # ROC Curve (only if both classes present)
    if np.isfinite(auc):
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        plt.figure(figsize=(5.1, 4.1))
        plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
        plt.plot([0, 1], [0, 1], linestyle="--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("Satellite Model - ROC Curve")
        plt.legend(loc="lower right")
        roc_path = reports_dir / f"{save_prefix}_roc_curve.png"
        plt.tight_layout()
        plt.savefig(roc_path, dpi=150)
        plt.close()
        print(f"Saved: {roc_path}")

    # Also print a few sample predictions with class-probabilities
    shown = 0
    max_show = 20
    with torch.no_grad():
        for x, _ in test_loader:
            x = x.to(device)
            probs = torch.softmax(model(x), dim=1).cpu()
            preds = probs.argmax(dim=1).tolist()
            for i, pr in zip(preds, probs):
                if shown >= max_show:
                    break
                prob_str = ", ".join(
                    f"{name}={pr[j].item():.3f}" for j, name in enumerate(class_names)
                )
                print(f"Pred: {class_names[i]} | {prob_str}")
                shown += 1
            if shown >= max_show:
                break


# -------------------------------
# Main
# -------------------------------
def main(
    train_dir: str | None = None,
    val_dir: str | None = None,
    test_dir: str | None = None,
    infer_dir: str | None = None,
    batch_size: int = 16,
    epochs: int = 5,
    lr: float = 1e-3,
    pretrained: bool = True,
):
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = torch.cuda.is_available()

    # Model
    model = SatelliteFireClassifier(num_classes=2, pretrained=pretrained).to(device)

    # Modes
    is_training_mode = bool(train_dir and val_dir and test_dir)
    is_eval_only_mode = bool(test_dir and not train_dir and not val_dir)
    is_infer_mode = infer_dir is not None

    # ---------------------------
    # Inference-only (unlabeled folder)
    # ---------------------------
    if is_infer_mode and not (is_training_mode or is_eval_only_mode):
        infer_path: str = infer_dir if infer_dir is not None else "./test_images"
        print(f"Device: {device}")
        infer_on_folder(model, infer_path, device)
        print(
            "\n(Confusion Matrix / ROC need labeled data; skipped in inference-only mode.)"
        )
        return

    # ---------------------------
    # Test-only evaluation (labeled ImageFolder at --test_dir)
    # ---------------------------
    if is_eval_only_mode:
        assert test_dir is not None, "test_dir must be provided for evaluation mode"
        print(f"Device: {device}")
        test_ds = datasets.ImageFolder(test_dir, transform=make_transforms(train=False))
        test_loader = DataLoader(test_ds, batch_size=batch_size)
        class_names = list(test_ds.classes)  # honor actual ordering in ImageFolder
        print(f"Classes: {class_names}")
        metrics_and_plots(
            model, test_loader, device, class_names, save_prefix="satellite"
        )
        return

    # ---------------------------
    # Training mode (train/val/test dirs provided)
    # ---------------------------
    assert train_dir is not None and val_dir is not None and test_dir is not None
    print(f"Device: {device}")
    train_loader, val_loader, test_loader, class_names = make_loaders(
        train_dir, val_dir, test_dir, batch_size=batch_size
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=lr)

    print("Starting training...\n")
    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_acc = accuracy(model, val_loader, device)
        print(
            f"Epoch {epoch+1}/{epochs} | Loss: {train_loss:.4f} | Val Acc: {val_acc:.2f}"
        )

    print("\nEvaluating on test set...")
    test_acc = accuracy(model, test_loader, device)
    print(f"Test Accuracy: {test_acc:.2f}")

    # Full test metrics & plots
    metrics_and_plots(
        model, test_loader, device, list(class_names), save_prefix="satellite"
    )


# -------------------------------
# CLI
# -------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="MobileNetV2 Fire/No-Fire (images only)"
    )
    # Training mode (folders must follow ImageFolder structure with class subfolders)
    parser.add_argument("--train_dir", type=str, help="Path to training images folder")
    parser.add_argument("--val_dir", type=str, help="Path to validation images folder")
    parser.add_argument("--test_dir", type=str, help="Path to test images folder")
    # Inference-only mode (plain folder with images, no subfolders required)
    parser.add_argument(
        "--infer_dir",
        type=str,
        default=None,
        help="Path to folder of images for unlabeled inference (e.g., ./some_folder)",
    )
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument(
        "--no_pretrained",
        action="store_true",
        help="Do NOT load ImageNet-pretrained weights",
    )
    args = parser.parse_args()

    main(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        test_dir=args.test_dir,
        infer_dir=args.infer_dir,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        pretrained=not args.no_pretrained,
    )
