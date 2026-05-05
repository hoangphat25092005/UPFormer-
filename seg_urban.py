import os
import json
import random
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm
from PIL import Image
import torch
from transformers import OneFormerProcessor, OneFormerForUniversalSegmentation
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error


# my config

image_dir = "./data_collection"
output_json = "./output/semantic_statistics.json"
final_json = "./final_statistic_output_svi_mapilary.json"
plots_dir  = "./output/correlation_plots"
model_id   = "shi-labs/oneformer_ade20k_swin_large"
image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp")

#Define a Perception types
perception_types = ["safety", "lively", "wealthy", "beautiful", "boring", "depressing"]

#Define a Class Mapping
class_mapping = {
    "0":  "road",
    "1":  "sidewalk",
    "2":  "building",
    "3":  "wall",
    "4":  "fence",
    "5":  "pole",
    "6":  "traffic light",
    "7":  "traffic sign",
    "8":  "vegetation",
    "9":  "terrain",
    "10": "sky",
    "11": "person",
    "12": "rider",
    "13": "car",
    "14": "truck",
    "15": "bus",
    "16": "train",
    "17": "motorcycle",
    "18": "bicycle",
}

num_classes  = len(class_mapping)
class_labels = [class_mapping[str(i)] for i in range(num_classes)]


# Utility helpers 

def get_class_name(class_id: int) -> str:
    return class_mapping[str(class_id)]


def get_all_images(folder: str) -> list:
    paths = []
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(image_extensions):
                paths.append(os.path.join(root, f))
    return sorted(paths)


def split_by_highest_score(data: list) -> dict:
    split_data = {cat: [] for cat in perception_types}
    for item in data:
        highest_type = item["highest_score"]["type"]
        if highest_type in split_data:
            split_data[highest_type].append(item)
    return split_data


def create_random_dictionary(weights=None) -> dict:
    """Tạo dictionary 19 key với tổng pixel = 2,097,152, phân bổ theo weights."""
    total = 2097152
    keys  = [str(i) for i in range(19)]
    if weights is None:
        weights = [1] * 19
    weights = [w / sum(weights) for w in weights]
    values = [int(total * w) for w in weights]
    diff = total - sum(values)
    for _ in range(abs(diff)):
        idx = random.choices(range(19), weights=weights)[0]
        if diff > 0:
            values[idx] += 1
        elif diff < 0 and values[idx] > 0:
            values[idx] -= 1
    return dict(zip(keys, values))


def create_list_of_dictionaries(n: int = 500, weights=None) -> list:
    return [create_random_dictionary(weights) for _ in range(n)]


# my correlation analysis

def compute_correlation_matrix(semantic_data: list, num_classes: int = num_classes) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes))
    for item in semantic_data:
        stats  = item["semantic_statistic"]
        keys   = list(stats.keys())
        values = list(stats.values())
        for i, key_i in enumerate(keys):
            for j, key_j in enumerate(keys):
                matrix[int(key_i), int(key_j)] += values[i] * values[j]
    total = np.sum(matrix)
    if total > 0:
        matrix /= total
    return matrix


def summarize_classes_with_totals(correlation_matrix: np.ndarray, rate: float = 100) -> tuple:
    """Return (negative_results, positive_results) — dicts of class_name → weighted sum."""
    negative_totals = {i: 0.0 for i in range(num_classes)}
    positive_totals = {i: 0.0 for i in range(num_classes)}

    for i in range(num_classes):
        for j in range(num_classes):
            val = correlation_matrix[i, j] * rate
            if correlation_matrix[i, j] <= 0:
                negative_totals[i] += val
                negative_totals[j] += val
            else:
                positive_totals[i] += val
                positive_totals[j] += val

    negative_results = {get_class_name(k): v for k, v in negative_totals.items() if v <= 0}
    positive_results = {get_class_name(k): v for k, v in positive_totals.items() if v > 0}
    return negative_results, positive_results


def plot_correlation(correlation_matrix: np.ndarray, urban_perp: str, plots_dir: str):
    os.makedirs(plots_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(correlation_matrix, interpolation="nearest", cmap="Oranges")
    ax.set_title(f'Correlation Matrix of Semantic Classes of "{urban_perp}"')
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(class_labels, rotation=90, fontsize=7)
    ax.set_yticklabels(class_labels, fontsize=7)
    plt.tight_layout()
    out_path = os.path.join(plots_dir, f"correlation_{urban_perp}.png")
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved → {out_path}")


# Segmentation pipeline 

def load_model(model_id: str, device: torch.device):
    print(f"Loading model: {model_id}")
    processor = OneFormerProcessor.from_pretrained(model_id)
    model = OneFormerForUniversalSegmentation.from_pretrained(model_id)
    model = model.to(device).eval()
    return processor, model


def segment_image(image_path: str, processor, model, device: torch.device) -> dict:
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, task_inputs=["semantic"], return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    seg_map = processor.post_process_semantic_segmentation(
        outputs, target_sizes=[image.size[::-1]]
    )[0]
    seg_np = seg_map.cpu().numpy()
    unique, counts = np.unique(seg_np, return_counts=True)
    return {str(int(cls)): int(cnt) for cls, cnt in zip(unique, counts)}


def run_segmentation(image_dir: str, output_json: str, model_id: str, device: torch.device):
    image_paths = get_all_images(image_dir)
    if not image_paths:
        raise FileNotFoundError(f"No images found in '{image_dir}'")
    print(f"Found {len(image_paths)} images")

    processor, model = load_model(model_id, device)

    results = {}
    failed  = []
    for img_path in tqdm(image_paths, desc="Segmenting"):
        try:
            stats = segment_image(img_path, processor, model, device)
            results[Path(img_path).name] = stats
        except Exception as exc:
            print(f"  [WARN] {img_path}: {exc}")
            failed.append(img_path)

    os.makedirs(os.path.dirname(output_json) or ".", exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(results, f, indent=4)

    print(f"Saved semantic statistics for {len(results)} images → '{output_json}'")
    if failed:
        print(f"Skipped {len(failed)} images due to errors.")

# Correlation 

def run_analysis(final_json: str, plots_dir: str):
    with open(final_json) as f:
        data = json.load(f)

    split_results = split_by_highest_score(data)

    for urban_perp in perception_types:
        semantic_data = split_results[urban_perp]
        if not semantic_data:
            print(f"No data for '{urban_perp}'")
            continue

        print(f"\n── {urban_perp} ({len(semantic_data)} samples) ──")
        matrix = compute_correlation_matrix(semantic_data)
        plot_correlation(matrix, urban_perp, plots_dir)

        neg, pos = summarize_classes_with_totals(matrix)
        print("  Positive correlations:", dict(sorted(pos.items(), key=lambda x: -x[1])[:5]))
        print("  Negative correlations:", dict(sorted(neg.items(), key=lambda x:  x[1])[:5]))


# Ridge Regression Training

def build_feature_matrix(data: list) -> tuple:
    """Return (X, scores_dict) where X is (N, num_classes) normalized pixel-ratio matrix
    and scores_dict maps perception_type → array of shape (N,)."""
    n = len(data)
    X = np.zeros((n, num_classes), dtype=np.float32)
    scores_dict = {p: np.zeros(n, dtype=np.float32) for p in perception_types}

    for i, item in enumerate(data):
        stats = item["semantic_statistic"]
        total_pixels = sum(stats.values()) or 1
        for class_id, count in stats.items():
            idx = int(class_id)
            if idx < num_classes:
                X[i, idx] = count / total_pixels

        for p in perception_types:
            score_val = item.get("scores", {}).get(p, None)
            if score_val is None:
                score_val = item.get(p, 0.0)
            scores_dict[p][i] = float(score_val)

    return X, scores_dict


def train_ridge_for_perception(
    X: np.ndarray,
    y: np.ndarray,
    alphas=(0.01, 0.1, 1.0, 10.0, 100.0),
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    model = RidgeCV(alphas=alphas, cv=5)
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    r2   = r2_score(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

    coef_ranked = sorted(
        zip(class_labels, model.coef_), key=lambda x: abs(x[1]), reverse=True
    )

    return {
        "model":      model,
        "scaler":     scaler,
        "best_alpha": float(model.alpha_),
        "r2":         float(r2),
        "rmse":       rmse,
        "coef_ranked": coef_ranked,
        "n_train":    len(X_train),
        "n_test":     len(X_test),
    }


def run_ridge_training(final_json: str, ridge_output: str):
    with open(final_json) as f:
        data = json.load(f)

    print(f"Loaded {len(data)} items from '{final_json}'")
    X, scores_dict = build_feature_matrix(data)
    print(f"Feature matrix shape: {X.shape}")

    summary = {}
    for perception in perception_types:
        y = scores_dict[perception]
        if np.all(y == 0):
            print(f"  [{perception}] No score data — skipping.")
            continue

        result = train_ridge_for_perception(X, y)
        summary[perception] = {
            "best_alpha": result["best_alpha"],
            "r2":         result["r2"],
            "rmse":       result["rmse"],
            "n_train":    result["n_train"],
            "n_test":     result["n_test"],
            "top_positive_classes": [
                {"class": c, "coef": round(v, 6)}
                for c, v in result["coef_ranked"] if v > 0
            ][:5],
            "top_negative_classes": [
                {"class": c, "coef": round(v, 6)}
                for c, v in result["coef_ranked"] if v < 0
            ][:5],
        }

        print(f"\n── {perception} ──")
        print(f"  alpha={result['best_alpha']}  R²={result['r2']:.4f}  RMSE={result['rmse']:.4f}")
        print(f"  Train/Test: {result['n_train']}/{result['n_test']}")
        print("  Top positive:", [(c, round(v, 4)) for c, v in result["coef_ranked"] if v > 0][:5])
        print("  Top negative:", [(c, round(v, 4)) for c, v in result["coef_ranked"] if v < 0][:5])

    os.makedirs(os.path.dirname(ridge_output) or ".", exist_ok=True)
    with open(ridge_output, "w") as f:
        json.dump(summary, f, indent=4)
    print(f"\nSaved Ridge Regression summary → '{ridge_output}'")


# CLI Argument

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Urban segmentation + semantic-perception correlation analysis."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    seg = sub.add_parser("segment", help="Run OneFormer segmentation on images.")
    seg.add_argument("--image_dir",   default=image_dir)
    seg.add_argument("--output_json", default=output_json)
    seg.add_argument("--model_id",    default=model_id)
    seg.add_argument("--device",      default=None)

    ana = sub.add_parser("analyze", help="Compute correlation matrices and save plots.")
    ana.add_argument("--final_json", default=final_json)
    ana.add_argument("--plots_dir",  default=plots_dir)

    trn = sub.add_parser("train", help="Train Ridge Regression models per perception type.")
    trn.add_argument("--final_json",    default=final_json)
    trn.add_argument("--ridge_output",  default="./output/ridge_regression_summary.json")

    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(
        args.device if hasattr(args, "device") and args.device
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Device: {device}")

    if args.command == "segment":
        run_segmentation(args.image_dir, args.output_json, args.model_id, device)
    elif args.command == "analyze":
        run_analysis(args.final_json, args.plots_dir)
    elif args.command == "train":
        run_ridge_training(args.final_json, args.ridge_output)


if __name__ == "__main__":
    main()
