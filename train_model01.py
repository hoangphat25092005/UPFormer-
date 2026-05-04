"""
Training script for Model_01.py (ViT-B/16 binary classifier) on Place Pulse 2.0.

How this was derived from eval.py:
  - eval.py uses softmax(pred)[0][1] → binary classification, num_class=2
  - eval.py uses T.Resize((384,384)) + same ImageNet normalization
  - eval.py runs 6 separate models, one per perception type
  - TrueSkill scores (continuous) are binarized at per-typ median for training
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms as T
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# add v2 folder to path so we can import Model_01.Net
sys.path.insert(0, os.path.dirname(__file__))
from Model_01 import Net

# Mapping eval.py name to PlacePulseDataset study_id
STUDY_TYPE_MAP = {
    "safety":     "50a68a51fdc9f05596000002",
    "lively":     "50f62c41a84ea7c5fdd2e454",
    "wealthy":    "50f62cb7a84ea7c5fdd2e458",
    "beautiful":  "5217c351ad93a7d3e7b07a64",
    "boring":     "50f62c68a84ea7c5fdd2e456",   # called "clean" in PlacePulse
    "depressing": "50f62ccfa84ea7c5fdd2e459",
}

# Identical to eval.py so val/test images are processed the same way
TRANSFORM = T.Compose([
    T.Resize((384, 384)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


#  Dataset Config

class PlacePulseBinaryDataset(Dataset):
    """
    Wraps qscores.tsv for a single perception type.
    Labels are binarized at the median TrueSkill score:
        label = 1  if score > median  (more X)
        label = 0  otherwise          (less X)
    """

    def __init__(self, qscores_path, img_dir, perception_type, split="train",
                 val_ratio=0.15, test_ratio=0.15, seed=42, transform=None):
        assert split in ("train", "val", "test")
        self.img_dir = img_dir
        self.transform = transform or TRANSFORM

        study_id = STUDY_TYPE_MAP[perception_type]
        df = pd.read_csv(qscores_path, sep="\t")
        df = df[df["study_id"] == study_id].copy()
        df = df[df["location_id"].apply(
            lambda lid: os.path.exists(os.path.join(img_dir, f"{lid}.jpg"))
        )]

        # Binarize at median (per-type threshold)
        median = df["trueskill.score"].median()
        df["label"] = (df["trueskill.score"] > median).astype(int)

        # Reproducible 70/15/15 split
        train_df, tmp_df = train_test_split(df, test_size=val_ratio + test_ratio,
                                            random_state=seed, stratify=df["label"])
        rel_test = test_ratio / (val_ratio + test_ratio)
        val_df, test_df = train_test_split(tmp_df, test_size=rel_test,
                                           random_state=seed, stratify=tmp_df["label"])

        self.df = {"train": train_df, "val": val_df, "test": test_df}[split].reset_index(drop=True)
        print(f"  [{perception_type}][{split}] {len(self.df)} samples "
              f"| label=1: {self.df['label'].sum()} "
              f"| label=0: {(self.df['label'] == 0).sum()}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, f"{row['location_id']}.jpg")
        img = Image.open(img_path).convert("RGB")
        img = self.transform(img)
        label = int(row["label"])
        return img, label


# ── Training helper function

def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for imgs, labels in tqdm(loader, leave=False):
            imgs, labels = imgs.to(device), labels.to(device)
            if train:
                optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            if train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return total_loss / len(loader), correct / total


def train_perception(perception_type, args):
    print(f"\n{'='*60}")
    print(f"Training: {perception_type}")
    print(f"{'='*60}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_ds = PlacePulseBinaryDataset(args.qscores, args.img_dir, perception_type, "train")
    val_ds = PlacePulseBinaryDataset(args.qscores, args.img_dir, perception_type, "val")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=args.workers, pin_memory=True)

    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path  = os.path.join(args.save_dir, f"{perception_type}.pth")

    # ── Build model & initial optimizer (head-only warmup) ───────────────────
    model = Net(num_class=2)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    model = model.to(device)

    backbone = model.module.model if hasattr(model, "module") else model.model
    for p in backbone.parameters():
        p.requires_grad = False
    for p in backbone.heads.parameters():
        p.requires_grad = True

    criterion  = nn.CrossEntropyLoss()
    optimizer  = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.head_lr, weight_decay=1e-4
    )

    start_epoch    = 1
    best_val_acc   = 0.0
    history        = []
    backbone_unfrozen = False

    # ── Resume from last checkpoint ──────────────────────────────────────────
    if args.resume and os.path.exists(ckpt_path):
        print(f"  Resuming from checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

        # Handle both new dict format and old bare-model format
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
        else:
            bare = ckpt.module if isinstance(ckpt, nn.DataParallel) else ckpt
            model.load_state_dict(bare.state_dict())
            ckpt = {}

        backbone_unfrozen = ckpt.get("backbone_unfrozen", False)

        # Rebuild optimizer matching the phase that was active when saved
        if backbone_unfrozen:
            for p in backbone.parameters():
                p.requires_grad = True
            optimizer = torch.optim.AdamW(model.parameters(),
                                          lr=args.finetune_lr, weight_decay=1e-4)

        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch  = ckpt["epoch"] + 1 if "epoch" in ckpt else 1
        best_val_acc = ckpt.get("best_val_acc", 0.0)
        history      = ckpt.get("history", [])
        print(f"  Resumed at epoch {start_epoch}  best_val_acc={best_val_acc:.4f}  "
              f"backbone_unfrozen={backbone_unfrozen}")
    elif args.resume:
        print(f"  --resume set but no checkpoint found at {ckpt_path}, starting fresh")

    for epoch in range(start_epoch, args.epochs + 1):
        # Unfreeze backbone after warmup to fine-tune end-to-end
        if not backbone_unfrozen and epoch == args.unfreeze_epoch:
            print(f"Unfreezing backbone at epoch {epoch}")
            for p in backbone.parameters():
                p.requires_grad = True
            optimizer = torch.optim.AdamW(model.parameters(),
                                          lr=args.finetune_lr, weight_decay=1e-4)
            backbone_unfrozen = True

        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader,   criterion, optimizer, device, train=False)

        print(f"Epoch {epoch:03d} | "
              f"train loss={train_loss:.4f} acc={train_acc:.4f} | "
              f"val loss={val_loss:.4f} acc={val_acc:.4f}")

        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc})

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            print(f" New best val_acc={best_val_acc:.4f}")

        # Single file: model object + full training state for resuming
        torch.save({
            "model":              model,
            "epoch":              epoch,
            "model_state_dict":   model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_acc":       best_val_acc,
            "backbone_unfrozen":  backbone_unfrozen,
            "history":            history,
        }, ckpt_path)

    print(f"  Best val accuracy for [{perception_type}]: {best_val_acc:.4f}")
    return history


# Argument parser

def parse_args():
    parser = argparse.ArgumentParser(description="Train Model_01 (ViT-B/16) on Place Pulse 2.0")
    parser.add_argument("--qscores", default="/mnt/mmlab2024nas/danh/place-pulse-dataset/data/qscores.tsv")
    parser.add_argument("--img_dir", default="/mnt/mmlab2024nas/danh/place-pulse-dataset/data/images/")
    parser.add_argument("--save_dir", default="./model_trained")
    parser.add_argument("--perceptions",  nargs="+", default=list(STUDY_TYPE_MAP.keys()), help="Subset of perceptions to train, e.g. --perceptions safety beautiful")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--head_lr", type=float, default=1e-3, help="LR for head-only warmup phase")
    parser.add_argument("--finetune_lr",   type=float, default=1e-4, help="LR after backbone is unfrozen")
    parser.add_argument("--unfreeze_epoch",type=int, default=3, help="Epoch at which backbone is unfrozen for end-to-end fine-tuning")
    parser.add_argument("--log", default="./train_log.json")
    parser.add_argument("--resume", action="store_true", help="Resume training from last checkpoint")
    return parser.parse_args()


# Main Execution
if __name__ == "__main__":
    args = parse_args()

    all_history = {}
    for p in args.perceptions:
        if p not in STUDY_TYPE_MAP:
            print(f"Unknown perception '{p}', skipping. Valid: {list(STUDY_TYPE_MAP.keys())}")
            continue
        all_history[p] = train_perception(p, args)

    with open(args.log, "w") as f:
        json.dump(all_history, f, indent=2)
    print(f"\nTraining log saved to {args.log}")
