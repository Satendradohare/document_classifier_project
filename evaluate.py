"""
Document Type Classifier — Evaluation & Metrics
================================================
Loads a trained checkpoint, runs evaluation on the test split,
and produces the full suite of assessment metrics required.

Outputs (all written to --output_dir):
  • test_report.txt          Full sklearn classification report
  • confusion_matrix.png     Normalised 16×16 heatmap
  • per_class_f1.png         Horizontal bar chart
  • roc_curves.png           One-vs-Rest ROC curves per class
  • metrics_summary.json     Machine-readable dict of all top-level metrics

Usage:
    python src/evaluate.py \
        --data_root /path/to/rvl-cdip \
        --checkpoint outputs/vit_rvlcdip/best_model.pt \
        --output_dir outputs/eval
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix,
    roc_curve, auc
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader
from transformers import ViTImageProcessor

sys.path.insert(0, str(Path(__file__).parent))
# from train import RVL_CDIP_CLASSES, NUM_CLASSES, build_model, RVLCDIPDataset
from quickstart_hf import (
    RVL_CDIP_CLASSES,
    NUM_CLASSES,
    build_model,
    LocalRVLCDIPDataset
)

# ────────────────────────────────────────────────────────────────────────────

def collect_predictions(model, loader, device):
    """Returns (labels, preds, probs) as numpy arrays."""
    model.eval()
    all_labels, all_preds, all_probs = [], [], []

    with torch.no_grad():
        for pixel_values, labels in loader:
            pixel_values = pixel_values.to(device)
            logits = model(pixel_values=pixel_values).logits
            probs  = F.softmax(logits, dim=-1).cpu().numpy()
            preds  = probs.argmax(axis=1)

            all_labels.extend(labels.numpy())
            all_preds.extend(preds)
            all_probs.append(probs)

    return (
        np.array(all_labels),
        np.array(all_preds),
        np.vstack(all_probs),
    )


# ── Plot helpers ─────────────────────────────────────────────────────────────

def save_confusion_matrix(labels, preds, class_names, out_dir):
    cm = confusion_matrix(labels, preds, normalize="true")
    fig, ax = plt.subplots(figsize=(15, 13))
    sns.heatmap(
        cm, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        ax=ax, linewidths=0.4, vmin=0, vmax=1,
        annot_kws={"size": 8},
    )
    ax.set_xlabel("Predicted Label", fontsize=13)
    ax.set_ylabel("True Label",      fontsize=13)
    ax.set_title(
        "Normalised Confusion Matrix — RVL-CDIP Test Set\n"
        "(cell value = fraction of true-class samples predicted as column class)",
        fontsize=13, fontweight="bold"
    )
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0,  fontsize=9)
    plt.tight_layout()
    path = out_dir / "confusion_matrix.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Confusion matrix  → {path}")


def save_per_class_f1(labels, preds, class_names, out_dir):
    report = classification_report(
        labels, preds, target_names=class_names,
        output_dict=True, zero_division=0,
    )
    f1s = [report[c]["f1-score"] for c in class_names]
    prec = [report[c]["precision"] for c in class_names]
    rec  = [report[c]["recall"]    for c in class_names]

    x = np.arange(len(class_names))
    width = 0.28
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.barh(x - width, prec, width, label="Precision", color="#2E86AB")
    ax.barh(x,         f1s,  width, label="F1",        color="#E84855")
    ax.barh(x + width, rec,  width, label="Recall",    color="#4CAF50")
    ax.set_yticks(x)
    ax.set_yticklabels(class_names, fontsize=10)
    ax.set_xlim(0, 1.08)
    ax.axvline(0.85, color="gray", linestyle="--", linewidth=1, label="0.85 line")
    ax.set_xlabel("Score", fontsize=12)
    ax.set_title("Per-Class Precision / F1 / Recall — Test Set",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    path = out_dir / "per_class_metrics.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Per-class metrics → {path}")


def save_roc_curves(labels, probs, class_names, out_dir):
    n_classes = len(class_names)
    labels_bin = label_binarize(labels, classes=list(range(n_classes)))

    fig, axes = plt.subplots(4, 4, figsize=(18, 16))
    axes = axes.flatten()

    for i, (cls, ax) in enumerate(zip(class_names, axes)):
        fpr, tpr, _ = roc_curve(labels_bin[:, i], probs[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color="#2E86AB", lw=2,
                label=f"AUC = {roc_auc:.3f}")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_title(cls, fontsize=9, fontweight="bold")
        ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
        ax.set_xlabel("FPR", fontsize=8); ax.set_ylabel("TPR", fontsize=8)
        ax.legend(fontsize=8)
        ax.tick_params(labelsize=7)

    fig.suptitle("One-vs-Rest ROC Curves — All 16 Classes",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = out_dir / "roc_curves.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ ROC curves        → {path}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}\n")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    model = build_model()

    state_dict = torch.load(
    args.checkpoint,
    map_location=device
)

    model.load_state_dict(state_dict)
    model.to(device)
    print(f"Loaded checkpoint: {args.checkpoint}\n")

    # Load test data
    processor = ViTImageProcessor.from_pretrained(
    "google/vit-base-patch16-224"
)

    test_root = Path(args.data_root) / "test" / "test"

    test_ds = LocalRVLCDIPDataset(
    test_root,
    processor
)
    test_loader = DataLoader(
    test_ds,
    batch_size=64,
    shuffle=False,
    num_workers=0
)

    # Collect predictions
    print("Running inference on test set …")
    labels, preds, probs = collect_predictions(model, test_loader, device)

    # ── Scalar metrics ────────────────────────────────────────────────────────
    acc       = accuracy_score(labels, preds)
    macro_f1  = f1_score(labels, preds, average="macro",    zero_division=0)
    micro_f1  = f1_score(labels, preds, average="micro",    zero_division=0)
    weighted_f1 = f1_score(labels, preds, average="weighted", zero_division=0)
    macro_prec  = precision_score(labels, preds, average="macro",    zero_division=0)
    macro_rec   = recall_score(labels, preds,    average="macro",    zero_division=0)

    print("\n" + "="*55)
    print("  SUMMARY METRICS — TEST SET")
    print("="*55)
    print(f"  Accuracy            : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  Macro Precision     : {macro_prec:.4f}")
    print(f"  Macro Recall        : {macro_rec:.4f}")
    print(f"  Macro F1            : {macro_f1:.4f}")
    print(f"  Micro F1            : {micro_f1:.4f}")
    print(f"  Weighted F1         : {weighted_f1:.4f}")
    print("="*55 + "\n")

    report_str = classification_report(
        labels, preds, target_names=RVL_CDIP_CLASSES, zero_division=0
    )
    print(report_str)

    # ── Save text report ──────────────────────────────────────────────────────
    report_path = out_dir / "test_report.txt"
    with open(report_path, "w") as f:
        f.write("DOCUMENT TYPE CLASSIFIER — TEST EVALUATION REPORT\n")
        f.write("=" * 55 + "\n")
        f.write(f"Accuracy            : {acc:.4f}  ({acc*100:.2f}%)\n")
        f.write(f"Macro Precision     : {macro_prec:.4f}\n")
        f.write(f"Macro Recall        : {macro_rec:.4f}\n")
        f.write(f"Macro F1            : {macro_f1:.4f}\n")
        f.write(f"Micro F1            : {micro_f1:.4f}\n")
        f.write(f"Weighted F1         : {weighted_f1:.4f}\n")
        f.write("=" * 55 + "\n\n")
        f.write(report_str)
    print(f"  ✓ Text report       → {report_path}")

    # ── Save JSON summary ─────────────────────────────────────────────────────
    summary = {
        "accuracy":     round(acc, 6),
        "macro_precision": round(macro_prec, 6),
        "macro_recall": round(macro_rec, 6),
        "macro_f1":     round(macro_f1, 6),
        "micro_f1":     round(micro_f1, 6),
        "weighted_f1":  round(weighted_f1, 6),
        "num_test_samples": int(len(labels)),
    }
    with open(out_dir / "metrics_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  ✓ JSON summary      → {out_dir / 'metrics_summary.json'}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    print("\nGenerating plots …")
    save_confusion_matrix(labels, preds, RVL_CDIP_CLASSES, out_dir)
    save_per_class_f1(labels, preds, RVL_CDIP_CLASSES, out_dir)
    save_roc_curves(labels, probs, RVL_CDIP_CLASSES, out_dir)

    print("\nEvaluation complete. All outputs in:", out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root",   required=True)
    parser.add_argument("--checkpoint",  required=True)
    parser.add_argument("--output_dir",  default="outputs/eval")
    args = parser.parse_args()
    main(args)
