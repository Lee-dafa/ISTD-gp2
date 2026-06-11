import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

from datasets.irstd_dataset import IRSTDDataset
from models.ablation_models import build_model, freeze_backbone_if_needed
from utils.config import load_config
from utils.metrics import compute_pd_counts


def parse_args():
    parser = argparse.ArgumentParser(description="Plot ROC and Pd-Fa curves for IRSTD.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--test-index-file", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--num-thresholds", type=int, default=101)
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def get_config_value(config, keys, default=None):
    current = config
    for key in keys:
        if current is None or key not in current:
            return default
        current = current[key]
    return current


def first_not_none(*values):
    for value in values:
        if value is not None:
            return value
    return None


def resolve_args(args):
    config = load_config(args.config) if args.config is not None else None

    args.data_root = first_not_none(
        args.data_root,
        get_config_value(config, ("dataset", "root")),
        "dataset/NUDT-SIRST",
    )
    args.image_dir = first_not_none(
        get_config_value(config, ("dataset", "test_image_dir")),
        "images",
    )
    args.mask_dir = first_not_none(
        get_config_value(config, ("dataset", "test_mask_dir")),
        "masks",
    )
    args.test_index_file = first_not_none(
        args.test_index_file,
        get_config_value(config, ("dataset", "test_index_file")),
        "img_idx/test_NUDT-SIRST.txt",
    )
    args.image_size = int(
        first_not_none(get_config_value(config, ("dataset", "image_size")), 512)
    )
    args.config_model_name = get_config_value(config, ("model", "name"))
    args.freeze_backbone = bool(
        first_not_none(get_config_value(config, ("model", "freeze_backbone")), True)
    )
    args.batch_size = int(
        first_not_none(args.batch_size, get_config_value(config, ("eval", "batch_size")), 1)
    )
    args.num_workers = int(
        first_not_none(
            args.num_workers,
            get_config_value(config, ("dataset", "num_workers")),
            0,
        )
    )
    args.save_dir = first_not_none(
        args.save_dir,
        str(Path(args.checkpoint).parent / "curves"),
    )
    args.device = first_not_none(
        args.device,
        get_config_value(config, ("eval", "device")),
        get_config_value(config, ("train", "device")),
        "auto",
    )

    return args


def get_device(device_arg):
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    device = torch.device(device_arg)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
    return device


def load_checkpoint_file(checkpoint_path, device):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    return torch.load(checkpoint_path, map_location=device)


def load_checkpoint(model, checkpoint):
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)


def build_dataset(args):
    return IRSTDDataset(
        root_dir=args.data_root,
        image_size=(args.image_size, args.image_size),
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        index_file=args.test_index_file,
    )


def collect_probabilities(model, loader, device):
    model.eval()
    prob_maps = []
    gt_masks = []

    with torch.no_grad():
        for images, masks, _ in loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            if isinstance(logits, dict):
                logits = logits["mask_logits"]

            probs = torch.sigmoid(logits).squeeze(1).cpu().numpy().astype(np.float32)
            masks = masks.squeeze(1).cpu().numpy().astype(np.uint8)

            for prob_map, mask in zip(probs, masks):
                prob_maps.append(prob_map)
                gt_masks.append((mask > 0).astype(np.uint8))

    return prob_maps, gt_masks


def compute_curve_points(prob_maps, gt_masks, thresholds, eps=1e-6):
    rows = []

    for threshold in thresholds:
        tp = fp = fn = tn = 0.0
        detected_objects = 0
        total_objects = 0

        for prob_map, gt_mask in zip(prob_maps, gt_masks):
            pred_mask = (prob_map >= threshold).astype(np.uint8)
            gt_mask = gt_mask.astype(np.uint8)

            pred_bool = pred_mask.astype(bool)
            gt_bool = gt_mask.astype(bool)

            tp += np.logical_and(pred_bool, gt_bool).sum(dtype=np.float64)
            fp += np.logical_and(pred_bool, np.logical_not(gt_bool)).sum(dtype=np.float64)
            fn += np.logical_and(np.logical_not(pred_bool), gt_bool).sum(dtype=np.float64)
            tn += np.logical_and(
                np.logical_not(pred_bool),
                np.logical_not(gt_bool),
            ).sum(dtype=np.float64)

            detected, total = compute_pd_counts(
                pred_mask[None, None, :, :],
                gt_mask[None, None, :, :],
            )
            detected_objects += detected
            total_objects += total

        total_pixels = tp + fp + fn + tn
        tpr = tp / (tp + fn + eps)
        fpr = fp / (fp + tn + eps)
        precision = tp / (tp + fp + eps)
        recall = tpr
        iou = tp / (tp + fp + fn + eps)
        f1 = 2.0 * precision * recall / (precision + recall + eps)
        pd = detected_objects / (total_objects + eps)
        fa = fp / (total_pixels + eps)

        rows.append(
            {
                "threshold": float(threshold),
                "tp": float(tp),
                "fp": float(fp),
                "fn": float(fn),
                "tn": float(tn),
                "tpr": float(tpr),
                "fpr": float(fpr),
                "precision": float(precision),
                "recall": float(recall),
                "iou": float(iou),
                "f1": float(f1),
                "pd": float(pd),
                "fa": float(fa),
            }
        )

    return rows


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "threshold",
        "tp",
        "fp",
        "fn",
        "tn",
        "tpr",
        "fpr",
        "precision",
        "recall",
        "iou",
        "f1",
        "pd",
        "fa",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def compute_auc(rows):
    fpr = np.array([row["fpr"] for row in rows], dtype=np.float64)
    tpr = np.array([row["tpr"] for row in rows], dtype=np.float64)
    order = np.argsort(fpr)
    return float(np.trapz(tpr[order], fpr[order]))


def plot_curves(rows, save_dir):
    if plt is None:
        print("matplotlib is not installed; skipped PNG curve generation.")
        return

    save_dir.mkdir(parents=True, exist_ok=True)
    auc = compute_auc(rows)

    fpr = [row["fpr"] for row in rows]
    tpr = [row["tpr"] for row in rows]
    fa = [row["fa"] for row in rows]
    pd = [row["pd"] for row in rows]

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, linewidth=2, label=f"AUC={auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Pixel-level ROC Curve")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_dir / "roc_curve.png", dpi=300)
    plt.close()

    plt.figure(figsize=(6, 5))
    plt.plot(fa, pd, linewidth=2)
    plt.xlabel("Fa")
    plt.ylabel("Pd")
    plt.title("Pd-Fa Curve")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_dir / "pd_fa_curve.png", dpi=300)
    plt.close()

    with (save_dir / "auc.txt").open("w", encoding="utf-8") as file:
        file.write(f"pixel_roc_auc: {auc:.6f}\n")


def main():
    args = resolve_args(parse_args())
    device = get_device(args.device)
    save_dir = Path(args.save_dir)

    dataset = build_dataset(args)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    checkpoint = load_checkpoint_file(args.checkpoint, device)
    model_name = (
        args.model_name
        or checkpoint.get("model_name")
        or args.config_model_name
        or "prior_guided"
    )

    print(f"Curve model: {model_name}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Save dir: {save_dir}")

    model = build_model(model_name).to(device)
    freeze_backbone_if_needed(model, freeze_backbone=args.freeze_backbone)
    load_checkpoint(model, checkpoint)

    prob_maps, gt_masks = collect_probabilities(model, loader, device)
    thresholds = np.linspace(0.0, 1.0, args.num_thresholds, dtype=np.float32)
    rows = compute_curve_points(prob_maps, gt_masks, thresholds)

    write_csv(rows, save_dir / "curve_points.csv")
    plot_curves(rows, save_dir)

    best_iou_row = max(rows, key=lambda row: row["iou"])
    best_f1_row = max(rows, key=lambda row: row["f1"])

    print("========== Curve Summary ==========")
    print(f"Pixel ROC AUC: {compute_auc(rows):.4f}")
    print(
        "Best IoU: "
        f"{best_iou_row['iou']:.4f} @ threshold={best_iou_row['threshold']:.3f}"
    )
    print(
        "Best F1: "
        f"{best_f1_row['f1']:.4f} @ threshold={best_f1_row['threshold']:.3f}"
    )
    print(f"Saved CSV: {save_dir / 'curve_points.csv'}")
    if plt is not None:
        print(f"Saved ROC: {save_dir / 'roc_curve.png'}")
        print(f"Saved Pd-Fa: {save_dir / 'pd_fa_curve.png'}")
    print("===================================")


if __name__ == "__main__":
    main()
