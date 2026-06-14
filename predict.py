"""
Document Type Classifier — Inference
=====================================
Run predictions on a single image or a directory of images.

Usage examples:
    # Single image
    python src/predict.py \
        --checkpoint outputs/vit_rvlcdip/best_model.pt \
        --image path/to/doc.tif

    # Directory (batch)
    python src/predict.py \
        --checkpoint outputs/vit_rvlcdip/best_model.pt \
        --image_dir path/to/docs/ \
        --output_csv results.csv
"""

import argparse
import csv
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import ViTImageProcessor

# Reuse from train.py
sys.path.insert(0, str(Path(__file__).parent))
from train import RVL_CDIP_CLASSES, NUM_CLASSES, build_model

SUPPORTED_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}


def load_model(checkpoint: str, device: torch.device):
    model = build_model()
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def predict_image(img_path: Path, model, processor, device, top_k: int = 3):
    img = Image.open(img_path).convert("RGB")
    enc = processor(images=img, return_tensors="pt")
    pixel_values = enc["pixel_values"].to(device)

    with torch.no_grad():
        logits = model(pixel_values=pixel_values).logits         # (1, 16)
        probs  = F.softmax(logits, dim=-1).squeeze(0).cpu()      # (16,)

    top_indices = probs.argsort(descending=True)[:top_k]
    results = [
        {
            "rank":        i + 1,
            "class":       RVL_CDIP_CLASSES[idx],
            "class_id":    idx.item(),
            "probability": probs[idx].item(),
        }
        for i, idx in enumerate(top_indices)
    ]
    return results


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")

    processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
    model     = load_model(args.checkpoint, device)
    print(f"Model loaded from {args.checkpoint}\n")

    # ── Single image ────────────────────────────────────────────────────────
    if args.image:
        img_path = Path(args.image)
        results  = predict_image(img_path, model, processor, device, top_k=3)
        print(f"Document : {img_path.name}")
        print("-" * 40)
        for r in results:
            bar = "█" * int(r["probability"] * 30)
            print(f"  #{r['rank']}  {r['class']:<30}  {r['probability']*100:5.1f}%  {bar}")
        return

    # ── Directory batch ─────────────────────────────────────────────────────
    if args.image_dir:
        img_dir = Path(args.image_dir)
        images  = [p for p in img_dir.rglob("*") if p.suffix.lower() in SUPPORTED_EXTS]
        print(f"Found {len(images)} images in {img_dir}")

        rows = []
        for img_path in images:
            try:
                results = predict_image(img_path, model, processor, device, top_k=1)
                top = results[0]
                rows.append({
                    "file":       str(img_path),
                    "prediction": top["class"],
                    "class_id":   top["class_id"],
                    "confidence": f"{top['probability']:.4f}",
                })
                print(f"  {img_path.name:<40} → {top['class']:<25} ({top['probability']*100:.1f}%)")
            except Exception as e:
                print(f"  ERROR processing {img_path}: {e}")
                rows.append({"file": str(img_path), "prediction": "ERROR",
                              "class_id": -1, "confidence": "0"})

        if args.output_csv:
            with open(args.output_csv, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["file", "prediction", "class_id", "confidence"])
                writer.writeheader()
                writer.writerows(rows)
            print(f"\nResults saved → {args.output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Document Type Classifier — Inference")
    parser.add_argument("--checkpoint",  required=True,
                        help="Path to best_model.pt checkpoint")
    parser.add_argument("--image",       default=None,
                        help="Single image file to classify")
    parser.add_argument("--image_dir",   default=None,
                        help="Directory of images to classify (batch mode)")
    parser.add_argument("--output_csv",  default="predictions.csv",
                        help="Output CSV path for batch predictions")
    args = parser.parse_args()

    if not args.image and not args.image_dir:
        parser.error("Provide --image or --image_dir")

    main(args)
