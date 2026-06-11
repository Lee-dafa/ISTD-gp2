from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


def save_prediction_mask(pred_logits, save_path, threshold=0.5):
    """Save binary prediction mask.

    Args:
        pred_logits: model output logits shaped [1, H, W] or [H, W].
        save_path: output image path.
        threshold: threshold after sigmoid.
    """
    pred_mask = _logits_to_binary_mask(pred_logits, threshold=threshold)
    mask_image = Image.fromarray((pred_mask * 255).astype(np.uint8), mode="L")
    _ensure_parent_dir(save_path)
    mask_image.save(save_path)


def save_probability_map(pred_logits, save_path):
    """Save sigmoid probability map as a grayscale image.

    White means high predicted target probability, black means low probability.
    This is useful when binary masks are all black or all white.
    """
    logits = _to_numpy(pred_logits).astype(np.float32)
    logits = _squeeze_to_hw(logits)
    prob_map = _sigmoid(logits)
    prob_image = Image.fromarray((prob_map * 255).astype(np.uint8), mode="L")
    _ensure_parent_dir(save_path)
    prob_image.save(save_path)


def save_overlay(image, pred_logits, gt_mask, save_path, threshold=0.5):
    """Save overlay visualization.

    Color rule:
        GT only: green
        Prediction only: red
        GT and Prediction overlap: yellow
    """
    image_rgb = _to_rgb_uint8(image)
    pred_mask = _logits_to_binary_mask(pred_logits, threshold=threshold)
    gt_mask = _mask_to_binary(gt_mask)

    pred_mask = _resize_mask_if_needed(pred_mask, image_rgb.shape[:2])
    gt_mask = _resize_mask_if_needed(gt_mask, image_rgb.shape[:2])

    overlay = _make_overlay(image_rgb, pred_mask, gt_mask)

    _ensure_parent_dir(save_path)
    Image.fromarray(overlay).save(save_path)


def save_comparison(image, gt_mask, pred_logits, save_path, threshold=0.5):
    """Save Input / GT / Prediction / Overlay comparison image."""
    image_rgb = _to_rgb_uint8(image)
    pred_mask = _logits_to_binary_mask(pred_logits, threshold=threshold)
    gt_mask = _mask_to_binary(gt_mask)

    pred_mask = _resize_mask_if_needed(pred_mask, image_rgb.shape[:2])
    gt_mask = _resize_mask_if_needed(gt_mask, image_rgb.shape[:2])

    gt_rgb = _mask_to_rgb(gt_mask, color=(0, 255, 0))
    pred_rgb = _mask_to_rgb(pred_mask, color=(255, 0, 0))
    overlay = _make_overlay(image_rgb, pred_mask, gt_mask)

    panels = [
        ("Input", image_rgb),
        ("GT", gt_rgb),
        ("Prediction", pred_rgb),
        ("Overlay", overlay),
    ]

    comparison = _make_titled_grid(panels)
    _ensure_parent_dir(save_path)
    comparison.save(save_path)


def _make_overlay(image_rgb, pred_mask, gt_mask, alpha=0.55):
    """Blend prediction and GT colors onto the original image."""
    overlay = image_rgb.astype(np.float32).copy()
    color_layer = np.zeros_like(overlay)

    gt_only = np.logical_and(gt_mask == 1, pred_mask == 0)
    pred_only = np.logical_and(pred_mask == 1, gt_mask == 0)
    overlap = np.logical_and(pred_mask == 1, gt_mask == 1)

    color_layer[gt_only] = np.array([0, 255, 0], dtype=np.float32)
    color_layer[pred_only] = np.array([255, 0, 0], dtype=np.float32)
    color_layer[overlap] = np.array([255, 255, 0], dtype=np.float32)

    colored_pixels = np.logical_or(np.logical_or(gt_only, pred_only), overlap)
    overlay[colored_pixels] = (
        (1.0 - alpha) * overlay[colored_pixels] + alpha * color_layer[colored_pixels]
    )

    return np.clip(overlay, 0, 255).astype(np.uint8)


def _make_titled_grid(panels, title_height=28, gap=8, bg_color=(255, 255, 255)):
    """Create a horizontal grid with titles above each panel."""
    pil_panels = []
    font = ImageFont.load_default()

    for title, array in panels:
        image = Image.fromarray(array.astype(np.uint8)).convert("RGB")
        canvas = Image.new(
            "RGB",
            (image.width, image.height + title_height),
            color=bg_color,
        )
        draw = ImageDraw.Draw(canvas)

        title_bbox = draw.textbbox((0, 0), title, font=font)
        title_width = title_bbox[2] - title_bbox[0]
        title_x = max((image.width - title_width) // 2, 0)
        draw.text((title_x, 7), title, fill=(0, 0, 0), font=font)
        canvas.paste(image, (0, title_height))
        pil_panels.append(canvas)

    total_width = sum(panel.width for panel in pil_panels) + gap * (len(pil_panels) - 1)
    total_height = max(panel.height for panel in pil_panels)
    grid = Image.new("RGB", (total_width, total_height), color=bg_color)

    x_offset = 0
    for panel in pil_panels:
        grid.paste(panel, (x_offset, 0))
        x_offset += panel.width + gap

    return grid


def _logits_to_binary_mask(pred_logits, threshold=0.5):
    """Apply sigmoid and threshold to logits."""
    logits = _to_numpy(pred_logits).astype(np.float32)
    logits = _squeeze_to_hw(logits)
    probs = _sigmoid(logits)
    return (probs >= threshold).astype(np.uint8)


def _mask_to_binary(mask):
    """Convert GT mask to binary 0/1 image."""
    mask = _to_numpy(mask)
    mask = _squeeze_to_hw(mask)
    return (mask > 0).astype(np.uint8)


def _to_rgb_uint8(image):
    """Convert tensor/array image in CHW or HWC format to RGB uint8 HWC."""
    image = _to_numpy(image)

    if image.ndim == 4:
        if image.shape[0] != 1:
            raise ValueError(f"Expected a single image, got batch shape {image.shape}")
        image = image[0]

    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)
    elif image.ndim == 3:
        if image.shape[0] in {1, 3} and image.shape[-1] not in {1, 3}:
            image = np.transpose(image, (1, 2, 0))
        if image.shape[-1] == 1:
            image = np.repeat(image, 3, axis=-1)
        elif image.shape[-1] != 3:
            raise ValueError(f"Cannot convert image with shape {image.shape} to RGB.")
    else:
        raise ValueError(f"Cannot convert image with shape {image.shape} to RGB.")

    image = image.astype(np.float32)
    if image.max() <= 1.0:
        image = image * 255.0

    return np.clip(image, 0, 255).astype(np.uint8)


def _mask_to_rgb(mask, color):
    """Render a binary mask with a single color."""
    mask = mask.astype(np.uint8)
    rgb = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    rgb[mask == 1] = np.array(color, dtype=np.uint8)
    return rgb


def _resize_mask_if_needed(mask, target_hw):
    """Resize mask to target size when logits and image sizes differ."""
    target_height, target_width = target_hw
    if mask.shape == (target_height, target_width):
        return mask

    mask_image = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
    mask_image = mask_image.resize((target_width, target_height), Image.Resampling.NEAREST)
    return (np.asarray(mask_image) > 0).astype(np.uint8)


def _squeeze_to_hw(array):
    """Accept [H, W], [1, H, W], or [1, 1, H, W] and return [H, W]."""
    array = np.asarray(array)

    if array.ndim == 4:
        if array.shape[0] != 1 or array.shape[1] != 1:
            raise ValueError(f"Expected shape [1, 1, H, W], got {array.shape}")
        array = array[0, 0]
    elif array.ndim == 3:
        if array.shape[0] == 1:
            array = array[0]
        elif array.shape[-1] == 1:
            array = array[..., 0]
        else:
            raise ValueError(f"Expected shape [1, H, W] or [H, W, 1], got {array.shape}")
    elif array.ndim != 2:
        raise ValueError(f"Expected mask/logits shape [H, W], got {array.shape}")

    return array


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _sigmoid(x):
    x = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x))


def _ensure_parent_dir(save_path):
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
