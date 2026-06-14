"""
Document Type Classifier — Training Pipeline
============================================
Dataset  : RVL-CDIP  (400 000 grayscale images, 16 classes)
Backbone : google/vit-base-patch16-224  (Vision Transformer, fine-tuned)
Framework: PyTorch + HuggingFace Transformers
Author   : Generated assessment implementation
"""

import os
import time
import json
import random
import logging
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

from PIL import Image
from transformers import ViTForImageClassification, ViTImageProcessor
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns

# ─── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("training.log")],
)
log = logging.getLogger(__name__)

# ─── Constants ──────────────────────────────────────────────────────────────
RVL_CDIP_CLASSES = [
    "letter",          # 0
    "form",            # 1
    "email",           # 2
    "handwritten",     # 3
    "advertisement",   # 4
    "scientific_report",  # 5
    "scientific_publication",  # 6
    "specification",   # 7
    "file_folder",     # 8
    "news_article",    # 9
    "budget",          # 10
    "invoice",         # 11
    "presentation",    # 12
    "questionnaire",   # 13
    "resume",          # 14
    "memo",            # 15
]
NUM_CLASSES = len(RVL_CDIP_CLASSES)   # 16
SEED = 42


# ─── Reproducibility ────────────────────────────────────────────────────────
def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─── Dataset ────────────────────────────────────────────────────────────────
class RVLCDIPDataset(Dataset):
    """
    Loads RVL-CDIP images from the official folder layout:
        <root>/
          images/
            imagesa/  ...  imagesz/
              *.tif
          labels/
            train.txt  val.txt  test.txt

    Each line in the label files:  relative/path/to/image.tif <space> <class_id>

    Grayscale TIFF images are converted to 3-channel RGB so the ViT
    image processor receives the expected (3, H, W) tensor.
    """

    def __init__(self, root: str, split: str, processor: ViTImageProcessor):
        assert split in ("train", "val", "test")
        self.root = Path(root)
        self.processor = processor
        self.samples: list[tuple[Path, int]] = []

        label_file = self.root / "labels" / f"{split}.txt"
        log.info(f"Loading {split} labels from {label_file}")

        with open(label_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                rel_path, cls_id = parts[0], int(parts[1])
                img_path = self.root / "images" / rel_path
                self.samples.append((img_path, cls_id))

        log.info(f"  → {len(self.samples):,} samples loaded for split='{split}'")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]

        # Load as grayscale → convert to RGB (ViT needs 3 channels)
        img = Image.open(img_path).convert("RGB")

        # ViTImageProcessor handles resize (224×224) + normalisation
        encoding = self.processor(images=img, return_tensors="pt")
        pixel_values = encoding["pixel_values"].squeeze(0)  # (3, 224, 224)

        return pixel_values, label


# ─── Model ──────────────────────────────────────────────────────────────────
def build_model(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> ViTForImageClassification:
    """
    Fine-tune google/vit-base-patch16-224.
    The classification head is replaced with a new linear layer sized
    to num_classes.  All backbone weights remain trainable (full fine-tune).
    """
    model_name = "google/vit-base-patch16-224"
    log.info(f"Loading backbone: {model_name}  (pretrained={pretrained})")

    model = ViTForImageClassification.from_pretrained(
        model_name,
        num_labels=num_classes,
        ignore_mismatched_sizes=True,   # replaces original 1000-class head
        id2label={i: c for i, c in enumerate(RVL_CDIP_CLASSES)},
        label2id={c: i for i, c in enumerate(RVL_CDIP_CLASSES)},
    )
    return model


# ─── Training Loop ──────────────────────────────────────────────────────────
def train_one_epoch(
    model, loader, optimizer, criterion, device, epoch: int, scaler=None
) -> dict:
    model.train()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for step, (pixel_values, labels) in enumerate(loader):
        pixel_values = pixel_values.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        if scaler:                          # Mixed precision
            with torch.cuda.amp.autocast():
                outputs = model(pixel_values=pixel_values)
                loss = criterion(outputs.logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(pixel_values=pixel_values)
            loss = criterion(outputs.logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        total_loss += loss.item()
        preds = outputs.logits.argmax(dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

        if step % 100 == 0:
            log.info(f"  Epoch {epoch} | Step {step}/{len(loader)} | Loss {loss.item():.4f}")

    avg_loss = total_loss / len(loader)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return {"loss": avg_loss, "accuracy": acc, "f1_macro": f1}


@torch.no_grad()
def evaluate(model, loader, criterion, device) -> dict:
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for pixel_values, labels in loader:
        pixel_values = pixel_values.to(device)
        labels = labels.to(device)

        outputs = model(pixel_values=pixel_values)
        loss = criterion(outputs.logits, labels)

        total_loss += loss.item()
        preds = outputs.logits.argmax(dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    return {
        "loss": avg_loss,
        "accuracy": acc,
        "f1_macro": f1,
        "predictions": all_preds,
        "labels": all_labels,
    }


# ─── Plotting ───────────────────────────────────────────────────────────────
def plot_training_curves(history: dict, out_dir: Path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    metrics = ["loss", "accuracy", "f1_macro"]
    titles  = ["Cross-Entropy Loss", "Accuracy", "Macro F1"]

    for ax, metric, title in zip(axes, metrics, titles):
        ax.plot(history["train"][metric], label="Train", marker="o", linewidth=2)
        ax.plot(history["val"][metric],   label="Val",   marker="s", linewidth=2, linestyle="--")
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.3)

    fig.suptitle("ViT Fine-Tune — Training Curves (RVL-CDIP)", fontsize=16, fontweight="bold")
    plt.tight_layout()
    out_path = out_dir / "training_curves.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Saved training curves → {out_path}")


def plot_confusion_matrix(labels, preds, class_names: list, out_dir: Path):
    cm = confusion_matrix(labels, preds, normalize="true")
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        cm, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        ax=ax, linewidths=0.5, vmin=0, vmax=1,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title("Normalised Confusion Matrix — Test Set", fontsize=14, fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    out_path = out_dir / "confusion_matrix.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Saved confusion matrix → {out_path}")


def plot_per_class_f1(labels, preds, class_names: list, out_dir: Path):
    report = classification_report(
        labels, preds, target_names=class_names,
        output_dict=True, zero_division=0
    )
    f1_scores = [report[c]["f1-score"] for c in class_names]

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ["#2E86AB" if s >= 0.85 else "#E84855" for s in f1_scores]
    bars = ax.barh(class_names, f1_scores, color=colors, edgecolor="white", height=0.65)
    ax.axvline(x=0.85, color="gray", linestyle="--", linewidth=1.2, label="0.85 threshold")
    for bar, score in zip(bars, f1_scores):
        ax.text(score + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{score:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1 Score", fontsize=12)
    ax.set_title("Per-Class F1 Score — Test Set", fontsize=14, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    out_path = out_dir / "per_class_f1.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Saved per-class F1 → {out_path}")


# ─── Main ───────────────────────────────────────────────────────────────────
def main(args):
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Processor & Datasets ────────────────────────────────────────────────
    processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")

    train_ds = RVLCDIPDataset(args.data_root, "train", processor)
    val_ds   = RVLCDIPDataset(args.data_root, "val",   processor)
    test_ds  = RVLCDIPDataset(args.data_root, "test",  processor)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size * 2, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size * 2, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    # ── Model ───────────────────────────────────────────────────────────────
    model = build_model(NUM_CLASSES)
    model.to(device)

    # ── Optimiser & Scheduler ───────────────────────────────────────────────
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()
    scaler    = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None

    # ── Training ────────────────────────────────────────────────────────────
    history = {"train": {m: [] for m in ["loss", "accuracy", "f1_macro"]},
               "val":   {m: [] for m in ["loss", "accuracy", "f1_macro"]}}
    best_val_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        log.info(f"\n{'='*60}")
        log.info(f"EPOCH {epoch}/{args.epochs}")
        log.info(f"{'='*60}")

        t0 = time.time()
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch, scaler
        )
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        log.info(
            f"Epoch {epoch} summary  |  "
            f"Train Loss={train_metrics['loss']:.4f}  Acc={train_metrics['accuracy']:.4f}  F1={train_metrics['f1_macro']:.4f}  |  "
            f"Val   Loss={val_metrics['loss']:.4f}  Acc={val_metrics['accuracy']:.4f}  F1={val_metrics['f1_macro']:.4f}  |  "
            f"Time={elapsed:.1f}s"
        )

        for m in ["loss", "accuracy", "f1_macro"]:
            history["train"][m].append(train_metrics[m])
            history["val"][m].append(val_metrics[m])

        # Save best checkpoint
        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            ckpt_path = out_dir / "best_model.pt"
            torch.save(model.state_dict(), ckpt_path)
            log.info(f"  ★  New best val acc={best_val_acc:.4f} → saved {ckpt_path}")

    # ── Test Evaluation ─────────────────────────────────────────────────────
    log.info("\nLoading best checkpoint for test evaluation …")
    model.load_state_dict(torch.load(out_dir / "best_model.pt", map_location=device))
    test_metrics = evaluate(model, test_loader, criterion, device)

    log.info(f"\n{'='*60}")
    log.info("TEST RESULTS")
    log.info(f"  Accuracy : {test_metrics['accuracy']:.4f}")
    log.info(f"  Macro F1 : {test_metrics['f1_macro']:.4f}")
    log.info(f"{'='*60}")

    report_str = classification_report(
        test_metrics["labels"],
        test_metrics["predictions"],
        target_names=RVL_CDIP_CLASSES,
        zero_division=0,
    )
    log.info("\nPer-class report:\n" + report_str)

    # ── Plots ───────────────────────────────────────────────────────────────
    plot_training_curves(history, out_dir)
    plot_confusion_matrix(
        test_metrics["labels"], test_metrics["predictions"],
        RVL_CDIP_CLASSES, out_dir
    )
    plot_per_class_f1(
        test_metrics["labels"], test_metrics["predictions"],
        RVL_CDIP_CLASSES, out_dir
    )

    # ── Save Artefacts ──────────────────────────────────────────────────────
    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    with open(out_dir / "test_report.txt", "w") as f:
        f.write(f"Test Accuracy : {test_metrics['accuracy']:.4f}\n")
        f.write(f"Test Macro F1 : {test_metrics['f1_macro']:.4f}\n\n")
        f.write(report_str)

    log.info("\nAll outputs written to:", out_dir)


# ─── CLI ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Document Type Classifier — Train")
    parser.add_argument("--data_root",    type=str,   required=True,
                        help="Path to RVL-CDIP dataset root (contains images/ and labels/)")
    parser.add_argument("--output_dir",   type=str,   default="outputs/vit_rvlcdip",
                        help="Directory to save checkpoints and plots")
    parser.add_argument("--epochs",       type=int,   default=10)
    parser.add_argument("--batch_size",   type=int,   default=32)
    parser.add_argument("--lr",           type=float, default=2e-5)
    parser.add_argument("--num_workers",  type=int,   default=4)
    args = parser.parse_args()
    main(args)
