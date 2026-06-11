from collections import defaultdict

import numpy as np
import torch

try:
    from scipy.ndimage import label as scipy_label
except ImportError:
    scipy_label = None


def calculate_metrics(pred_logits, gt_mask, threshold=0.5, eps=1e-6):
    """Calculate IRSTD segmentation and detection metrics for a batch.

    Args:
        pred_logits: predicted logits shaped [B, 1, H, W].
        gt_mask: ground-truth mask shaped [B, 1, H, W].
        threshold: threshold applied after sigmoid.
        eps: small value to avoid division by zero.

    Returns:
        Dict with IoU, F1, Pd, and Fa.
    """
    pred_mask, gt_mask = prepare_binary_masks(pred_logits, gt_mask, threshold)
    stats = compute_metric_stats(pred_mask, gt_mask, eps=eps)
    return stats_to_metrics(stats, eps=eps)


def prepare_binary_masks(pred_logits, gt_mask, threshold=0.5):
    """Convert logits and GT masks to binary NumPy arrays."""
    pred_logits = _ensure_bchw(_to_numpy(pred_logits))
    gt_mask = _ensure_bchw(_to_numpy(gt_mask))

    if pred_logits.shape != gt_mask.shape:
        raise ValueError(
            f"pred_logits shape {pred_logits.shape} does not match "
            f"gt_mask shape {gt_mask.shape}"
        )

    pred_probs = _sigmoid(pred_logits)
    pred_mask = (pred_probs >= threshold).astype(np.uint8)
    gt_mask = (gt_mask > 0).astype(np.uint8)

    return pred_mask, gt_mask


def compute_metric_stats(pred_mask, gt_mask, eps=1e-6):
    """Compute raw counts used by the final metrics."""
    pred_mask = _ensure_bchw(pred_mask).astype(np.uint8)
    gt_mask = _ensure_bchw(gt_mask).astype(np.uint8)

    if pred_mask.shape != gt_mask.shape:
        raise ValueError(
            f"pred_mask shape {pred_mask.shape} does not match "
            f"gt_mask shape {gt_mask.shape}"
        )

    pred_bool = pred_mask.astype(bool)
    gt_bool = gt_mask.astype(bool)

    tp = np.logical_and(pred_bool, gt_bool).sum(dtype=np.float64)
    fp = np.logical_and(pred_bool, np.logical_not(gt_bool)).sum(dtype=np.float64)
    fn = np.logical_and(np.logical_not(pred_bool), gt_bool).sum(dtype=np.float64)
    total_pixels = np.float64(pred_mask.size)

    # Previous nIoU formula kept for reference:
    # image_iou_sum = 0.0
    # for batch_index in range(pred_mask.shape[0]):
    #     pred_i = pred_bool[batch_index]
    #     gt_i = gt_bool[batch_index]
    #     intersection = np.logical_and(pred_i, gt_i).sum(dtype=np.float64)
    #     union = np.logical_or(pred_i, gt_i).sum(dtype=np.float64)
    #     image_iou_sum += intersection / (union + eps)

    detected_objects, total_objects = compute_pd_counts(pred_mask, gt_mask)

    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "total_pixels": float(total_pixels),
        "num_images": int(pred_mask.shape[0]),
        "detected_objects": int(detected_objects),
        "total_objects": int(total_objects),
    }


def stats_to_metrics(stats, eps=1e-6):
    """Convert accumulated counts into final metric values."""
    tp = stats["tp"]
    fp = stats["fp"]
    fn = stats["fn"]
    total_pixels = stats["total_pixels"]
    detected_objects = stats["detected_objects"]
    total_objects = stats["total_objects"]

    # IoU = Area of Overlap / Area of Union = TP / (TP + FP + FN).
    iou = tp / (tp + fp + fn + eps)

    # Previous mIoU/nIoU formulas kept for reference:
    # bg_iou = tn / (tn + fp + fn + eps)
    # miou = 0.5 * (iou + bg_iou)
    # niou = stats["image_iou_sum"] / (num_images + eps)

    # F1 uses precision and recall:
    # precision = TP / (TP + FP), recall = TP / (TP + FN).
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)

    # Pd = correctly detected targets / all ground-truth targets.
    pd = detected_objects / (total_objects + eps)

    # Fa = false-positive pixels / all pixels.
    fa = fp / (total_pixels + eps)

    return {
        "iou": float(iou),
        "f1": float(f1),
        "pd": float(pd),
        "fa": float(fa),
    }


def compute_pd_counts(pred_mask, gt_mask):
    """Count detected GT connected components for target-level Pd."""
    pred_mask = _ensure_bchw(pred_mask).astype(np.uint8)
    gt_mask = _ensure_bchw(gt_mask).astype(np.uint8)

    detected_objects = 0
    total_objects = 0

    for batch_index in range(gt_mask.shape[0]):
        pred_i = pred_mask[batch_index, 0].astype(bool)
        gt_i = gt_mask[batch_index, 0].astype(bool)

        labels, num_objects = connected_components(gt_i)
        total_objects += num_objects

        for object_id in range(1, num_objects + 1):
            gt_object = labels == object_id
            if np.logical_and(pred_i, gt_object).any():
                detected_objects += 1

    return detected_objects, total_objects


def connected_components(binary_mask):
    """Label connected components with 8-connectivity."""
    binary_mask = binary_mask.astype(bool)

    if scipy_label is not None:
        structure = np.ones((3, 3), dtype=np.uint8)
        return scipy_label(binary_mask, structure=structure)

    return _connected_components_numpy(binary_mask)


def _connected_components_numpy(binary_mask):
    """Small NumPy fallback when SciPy is not installed."""
    height, width = binary_mask.shape
    labels = np.zeros((height, width), dtype=np.int32)
    visited = np.zeros((height, width), dtype=bool)
    current_label = 0

    neighbors = [
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    ]

    for row in range(height):
        for col in range(width):
            if visited[row, col] or not binary_mask[row, col]:
                continue

            current_label += 1
            stack = [(row, col)]
            visited[row, col] = True
            labels[row, col] = current_label

            while stack:
                cur_row, cur_col = stack.pop()
                for d_row, d_col in neighbors:
                    next_row = cur_row + d_row
                    next_col = cur_col + d_col

                    if next_row < 0 or next_row >= height:
                        continue
                    if next_col < 0 or next_col >= width:
                        continue
                    if visited[next_row, next_col] or not binary_mask[next_row, next_col]:
                        continue

                    visited[next_row, next_col] = True
                    labels[next_row, next_col] = current_label
                    stack.append((next_row, next_col))

    return labels, current_label


class MetricTracker:
    """Accumulate IRSTD metrics over a full validation/test set."""

    def __init__(self, threshold=0.5, eps=1e-6):
        self.threshold = threshold
        self.eps = eps
        self.reset()

    def reset(self):
        self.stats = defaultdict(float)
        self.stats["num_images"] = 0
        self.stats["detected_objects"] = 0
        self.stats["total_objects"] = 0

    def update(self, pred_logits, gt_mask):
        """Update tracker with one batch and return current batch metrics."""
        pred_mask, gt_mask = prepare_binary_masks(
            pred_logits,
            gt_mask,
            threshold=self.threshold,
        )
        batch_stats = compute_metric_stats(pred_mask, gt_mask, eps=self.eps)

        for key, value in batch_stats.items():
            self.stats[key] += value

        return stats_to_metrics(batch_stats, eps=self.eps)

    def average(self):
        """Return average metrics over all updated batches."""
        if self.stats["num_images"] == 0:
            return {
                "iou": 0.0,
                "f1": 0.0,
                "pd": 0.0,
                "fa": 0.0,
            }

        return stats_to_metrics(self.stats, eps=self.eps)


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _ensure_bchw(x):
    if x.ndim == 2:
        x = x[None, None, :, :]
    elif x.ndim == 3:
        x = x[:, None, :, :]
    elif x.ndim == 4:
        if x.shape[1] != 1:
            raise ValueError(f"Expected channel dimension to be 1, got {x.shape[1]}")
    else:
        raise ValueError(f"Expected shape [B, 1, H, W], got {x.shape}")

    return x


def _sigmoid(x):
    x = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x))
