import os
import random
import argparse
import logging
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import ViTForImageClassification, ViTImageProcessor
from sklearn.metrics import accuracy_score, f1_score, classification_report

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s")
log = logging.getLogger(__name__)

RVL_CDIP_CLASSES = [
    "letter", "form", "email", "handwritten", "advertisement",
    "scientific_report", "scientific_publication", "specification",
    "file_folder", "news_article", "budget", "invoice",
    "presentation", "questionnaire", "resume", "memo",
]
NUM_CLASSES = 16
SEED = 42
IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

class LocalRVLCDIPDataset(Dataset):
    def __init__(self, root, processor, max_samples=None):
        self.processor = processor
        self.samples   = []
        label_map = {}
        for i, c in enumerate(RVL_CDIP_CLASSES):
            label_map[c.lower()] = i
            label_map[c.lower().replace("_", " ")] = i
        for class_dir in sorted(Path(root).iterdir()):
            if not class_dir.is_dir():
                continue
            key = class_dir.name.lower()
            if key not in label_map:
                log.warning(f"  Skipping unknown folder: '{class_dir.name}'")
                continue
            label = label_map[key]
            for img_path in class_dir.iterdir():
                if img_path.suffix.lower() in IMG_EXTENSIONS:
                    self.samples.append((img_path, label))
        if not self.samples:
            raise RuntimeError(f"No images found under: {root}")
        if max_samples and max_samples < len(self.samples):
            step = max(1, len(self.samples) // max_samples)
            self.samples = self.samples[::step][:max_samples]
        log.info(f"  {Path(root).name}: {len(self.samples):,} images")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        enc   = self.processor(images=image, return_tensors="pt")
        return enc["pixel_values"].squeeze(0), label

def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

def build_model():
    return ViTForImageClassification.from_pretrained(
        "google/vit-base-patch16-224",
        num_labels=NUM_CLASSES,
        ignore_mismatched_sizes=True,
        id2label={i: c for i, c in enumerate(RVL_CDIP_CLASSES)},
        label2id={c: i for i, c in enumerate(RVL_CDIP_CLASSES)},
    )

def run_epoch(model, loader, optimizer, criterion, device, train=True, scaler=None):
    model.train(train)
    total_loss = 0.0
    all_preds, all_labels = [], []
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for pv, labels in loader:
            pv, labels = pv.to(device), labels.to(device)
            if train:
                optimizer.zero_grad()
                if scaler:
                    with torch.amp.autocast("cuda"):
                        logits = model(pixel_values=pv).logits
                        loss   = criterion(logits, labels)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    logits = model(pixel_values=pv).logits
                    loss   = criterion(logits, labels)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
            else:
                logits = model(pixel_values=pv).logits
                loss   = criterion(logits, labels)
            total_loss += loss.item()
            all_preds.extend(logits.argmax(-1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return {
        "loss":     total_loss / len(loader),
        "accuracy": accuracy_score(all_labels, all_preds),
        "f1_macro": f1_score(all_labels, all_preds, average="macro", zero_division=0),
    }

def main(args):
    set_seed()
    device = get_device()
    log.info(f"Device     : {device}")
    log.info(f"Mode       : {'SMOKE TEST' if args.smoke_test else 'FULL TRAINING'}")
    log.info(f"Data root  : {args.data_dir}\n")

    data_root  = Path(args.data_dir)
    train_root = data_root / "train" / "train"
    val_root   = data_root / "valid" / "valid"
    test_root  = data_root / "test"  / "test"

    if not train_root.exists():
        raise FileNotFoundError(f"Train folder not found: {train_root}")
    if not val_root.exists():
        raise FileNotFoundError(f"Valid folder not found: {val_root}")
    if not test_root.exists():
        log.info("No test/test/ folder — using valid/valid/ for testing")
        test_root = val_root

    processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
    n_train = 2000 if args.smoke_test else None
    n_val   = 400  if args.smoke_test else None
    n_test  = 400  if args.smoke_test else None

    log.info("Scanning dataset folders ...")
    train_ds = LocalRVLCDIPDataset(train_root, processor, max_samples=n_train)
    val_ds   = LocalRVLCDIPDataset(val_root,   processor, max_samples=n_val)
    test_ds  = LocalRVLCDIPDataset(test_root,  processor, max_samples=n_test)

    bs  = args.batch_size
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, bs,     shuffle=True,  num_workers=0, pin_memory=pin)
    val_loader   = DataLoader(val_ds,   bs * 2, shuffle=False, num_workers=0, pin_memory=pin)
    test_loader  = DataLoader(test_ds,  bs * 2, shuffle=False, num_workers=0, pin_memory=pin)

    model     = build_model().to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()
    scaler    = torch.amp.GradScaler("cuda") if torch.cuda.is_available() else None

    best_val_acc = 0.0
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        log.info(f"\nEpoch {epoch}/{args.epochs}")
        tr = run_epoch(model, train_loader, optimizer, criterion, device, train=True,  scaler=scaler)
        vl = run_epoch(model, val_loader,   optimizer, criterion, device, train=False, scaler=None)
        scheduler.step()
        log.info(f"  Train  loss={tr['loss']:.4f}  acc={tr['accuracy']:.4f}  f1={tr['f1_macro']:.4f}")
        log.info(f"  Val    loss={vl['loss']:.4f}  acc={vl['accuracy']:.4f}  f1={vl['f1_macro']:.4f}")
        if vl["accuracy"] > best_val_acc:
            best_val_acc = vl["accuracy"]
            torch.save(model.state_dict(), out_dir / "best_model.pt")
            log.info(f"  Best val acc={best_val_acc:.4f} — checkpoint saved")

    log.info("\n--- Loading best model for test evaluation ---")
    model.load_state_dict(torch.load(out_dir / "best_model.pt", map_location=device, weights_only=True))
    te = run_epoch(model, test_loader, None, criterion, device, train=False)
    log.info(f"Test  acc={te['accuracy']:.4f}  f1={te['f1_macro']:.4f}")

    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for pv, labels in test_loader:
            logits = model(pixel_values=pv.to(device)).logits
            all_preds.extend(logits.argmax(-1).cpu().numpy())
            all_labels.extend(labels.numpy())

    report = classification_report(all_labels, all_preds, target_names=RVL_CDIP_CLASSES, zero_division=0)
    log.info("\n" + report)
    with open(out_dir / "test_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Test Accuracy : {te['accuracy']:.4f}\n")
        f.write(f"Test Macro F1 : {te['f1_macro']:.4f}\n\n")
        f.write(report)
    log.info(f"\nDone. Outputs saved to: {out_dir}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",   type=str, required=True,
                   help="Root folder containing train/train/, valid/valid/, test/test/")
    p.add_argument("--smoke_test", action="store_true")
    p.add_argument("--epochs",     type=int,   default=10)
    p.add_argument("--batch_size", type=int,   default=32)
    p.add_argument("--lr",         type=float, default=2e-5)
    p.add_argument("--output_dir", type=str,   default="outputs/vit_rvlcdip")
    main(p.parse_args())
