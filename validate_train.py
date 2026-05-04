"""
Validation script — kiểm chứng rằng:
  1. Model được train bởi train_model01.py tương thích hoàn toàn với eval.py
  2. Score output của trained model khớp với range [0, 10] như eval.py kỳ vọng
  3. Test set accuracy và thống kê phân phối score

Chạy sau khi train xong:
  python validate_train.py --model_dir ./model_trained --img_dir ... --qscores ...
"""

import os
import sys
import argparse
import json
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms as T
from torch.utils.data import DataLoader
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))
from Model_01 import Net
from train_model01 import PlacePulseBinaryDataset, STUDY_TYPE_MAP, TRANSFORM


SOFTMAX = nn.Softmax(dim=1)


def predict_score(model, img_path, device):
    """Identical logic to eval.py predict() — returns score in [0, 10]."""
    img = Image.open(img_path).convert("RGB")
    img = TRANSFORM(img).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = model(img)
    score = SOFTMAX(pred)[0][1].item()
    return round(score * 10, 2)


def evaluate_test_set(perception_type, model_path, args, device):
    print(f"\n[{perception_type}] Loading model from {model_path}")
    loaded = torch.load(model_path, map_location=device, weights_only=False)
    model = loaded["model"] if isinstance(loaded, dict) else loaded
    if isinstance(model, nn.DataParallel):
        model = model.module
    model.eval().to(device)

    test_ds = PlacePulseBinaryDataset(args.qscores, args.img_dir,
                                      perception_type, split="test")
    test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                             shuffle=False, num_workers=2, pin_memory=True)

    # ── 1. Classification accuracy on test set ────────────────────────────────
    correct, total = 0, 0
    all_probs, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in tqdm(test_loader, desc="  classif eval"):
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs)
            probs = SOFTMAX(logits)[:, 1]
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_probs.extend(probs.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    acc = correct / total
    print(f"  Test accuracy : {acc:.4f}  ({correct}/{total})")

    # ── 2. Score distribution matches eval.py range [0, 10] ───────────────────
    scores = [round(p * 10, 2) for p in all_probs]
    print(f"  Score range   : [{min(scores):.2f}, {max(scores):.2f}]  (expected [0, 10])")
    print(f"  Score mean    : {np.mean(scores):.2f}")
    print(f"  Score std     : {np.std(scores):.2f}")

    # ── 3. Sanity: eval.py predict() on a few real images ────────────────────
    sample_rows = test_ds.df.head(3)
    print(f"  Sample predictions (eval.py predict() logic):")
    for _, row in sample_rows.iterrows():
        img_path = os.path.join(args.img_dir, f"{row['location_id']}.jpg")
        s = predict_score(model, img_path, device)
        print(f"    {row['location_id']}  true_label={int(row['label'])}  score={s}")

    # ── 4. Check model output shape is compatible with eval.py ────────────────
    dummy = torch.randn(1, 3, 384, 384).to(device)
    with torch.no_grad():
        out = model(dummy)
    assert out.shape == (1, 2), \
        f"Output shape mismatch: got {out.shape}, expected (1, 2)"
    print(f"  Output shape  : {tuple(out.shape)} ✓  (compatible with eval.py)")

    return {"perception": perception_type, "test_acc": acc,
            "score_min": min(scores), "score_max": max(scores),
            "score_mean": float(np.mean(scores)), "score_std": float(np.std(scores))}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir",   default="./model_trained")
    p.add_argument("--qscores",     default="/mnt/mmlab2024nas/danh/place-pulse-dataset/data/qscores.tsv")
    p.add_argument("--img_dir",     default="/mnt/mmlab2024nas/danh/place-pulse-dataset/data/images/")
    p.add_argument("--perceptions", nargs="+", default=list(STUDY_TYPE_MAP.keys()))
    p.add_argument("--batch_size",  type=int, default=32)
    p.add_argument("--out",         default="./validate_results.json")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    results = []
    for p in args.perceptions:
        model_path = os.path.join(args.model_dir, f"{p}.pth")
        if not os.path.exists(model_path):
            print(f"[{p}] model not found at {model_path}, skipping")
            continue
        r = evaluate_test_set(p, model_path, args, device)
        results.append(r)

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nValidation results saved to {args.out}")
    print("\nSummary:")
    for r in results:
        print(f"  {r['perception']:12s} test_acc={r['test_acc']:.4f}  "
              f"score=[{r['score_min']:.1f},{r['score_max']:.1f}]")
