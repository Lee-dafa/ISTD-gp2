import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from models.ablation_models import build_model
from models.dnanet_decoder import DNANetDecoder
from models.prior_model import PriorGuidedModel
from models.simple_decoder import SimpleDecoder
from utils.config import load_config, to_plain_dict
from utils.visualize import (
    save_comparison,
    save_overlay,
    save_prediction_mask,
    save_probability_map,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Run single-image inference.")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file, for example configs/config.yaml.",
    )
    parser.add_argument(
        "--image_path",
        "--image",
        dest="image_path",
        type=str,
        required=True,
        help="Path to a single infrared image.",
    )
    parser.add_argument(
        "--mask_path",
        type=str,
        default=None,
        help="Optional ground-truth mask path. If provided, overlay and comparison are saved.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Checkpoint path. Default: checkpoints/best.pth.",
    )
    parser.add_argument(
        "--save_dir",
        "--output-dir",
        dest="save_dir",
        type=str,
        default=None,
        help="Directory used to save inference results.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Threshold used to binarize sigmoid predictions.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use: auto, cpu, cuda, or cuda:0.",
    )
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
    args.model_config = to_plain_dict(config) if config is not None else None

    args.image_size = int(
        first_not_none(get_config_value(config, ("dataset", "image_size")), 512)
    )
    args.checkpoint = first_not_none(
        args.checkpoint,
        get_config_value(config, ("infer", "checkpoint")),
        "checkpoints/best.pth",
    )
    args.save_dir = first_not_none(
        args.save_dir,
        get_config_value(config, ("infer", "save_dir")),
        "results",
    )
    args.threshold = float(
        first_not_none(args.threshold, get_config_value(config, ("infer", "threshold")), 0.5)
    )
    args.device = first_not_none(
        args.device,
        get_config_value(config, ("infer", "device")),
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


def load_image(image_path, image_size=(512, 512)):
    original_image = Image.open(image_path).convert("RGB")
    resized_image = original_image.resize(image_size, Image.Resampling.BILINEAR)

    image_array = np.asarray(resized_image, dtype=np.float32) / 255.0
    image_tensor = torch.from_numpy(image_array).permute(2, 0, 1).unsqueeze(0)

    return image_tensor, original_image


def resolve_checkpoint_path(checkpoint_path):
    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.is_file():
        return checkpoint_path

    candidates = []
    search_dirs = [checkpoint_path.parent]
    if checkpoint_path.parent != Path("checkpoints"):
        search_dirs.append(Path("checkpoints"))

    for search_dir in search_dirs:
        if search_dir.is_dir():
            candidates.extend(sorted(search_dir.glob("prior_guided_epoch_*.pth")))

    if candidates:
        latest_checkpoint = candidates[-1]
        print(
            f"Checkpoint not found: {checkpoint_path}. "
            f"Using latest available checkpoint instead: {latest_checkpoint}"
        )
        return latest_checkpoint

    available = []
    for search_dir in search_dirs:
        if search_dir.is_dir():
            available.extend(str(path) for path in sorted(search_dir.glob("*.pth")))

    available_text = "\n".join(f"  {path}" for path in available) or "  No .pth files found."
    raise FileNotFoundError(
        f"Checkpoint not found: {checkpoint_path}\n"
        "Please train the current model first so checkpoints/best.pth is created, "
        "or pass an existing checkpoint with --checkpoint.\n"
        f"Available checkpoints:\n{available_text}"
    )


def load_checkpoint_file(checkpoint_path, device):
    checkpoint_path = resolve_checkpoint_path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    return checkpoint_path, checkpoint


def build_model_from_checkpoint(checkpoint, config=None):
    if "model_state_dict" in checkpoint and "model_name" in checkpoint:
        model_name = checkpoint["model_name"]
        print(f"Detected checkpoint model: {model_name}")
        return build_model(model_name, config=checkpoint.get("model_config") or config)

    decoder = None
    decoder_state = checkpoint.get("decoder_state_dict")
    model_state = checkpoint.get("model_state_dict")

    if decoder_state is not None:
        decoder_keys = list(decoder_state.keys())
    elif model_state is not None:
        decoder_keys = [
            key.removeprefix("decoder.")
            for key in model_state.keys()
            if key.startswith("decoder.")
        ]
    else:
        decoder_keys = []

    if any(key.startswith("decoder.") for key in decoder_keys):
        decoder = SimpleDecoder()
        print("Detected checkpoint decoder: SimpleDecoder")
    elif any(key.startswith("input_projection.") for key in decoder_keys):
        decoder = DNANetDecoder()
        print("Detected checkpoint decoder: DNANetDecoder")

    return PriorGuidedModel(decoder=decoder)


def load_checkpoint(model, checkpoint):
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        if "fusion_state_dict" in checkpoint:
            model.fusion.load_state_dict(checkpoint["fusion_state_dict"])
        if "decoder_state_dict" in checkpoint:
            model.decoder.load_state_dict(checkpoint["decoder_state_dict"])

        if "fusion_state_dict" not in checkpoint and "decoder_state_dict" not in checkpoint:
            model.load_state_dict(checkpoint)


def main():
    args = resolve_args(parse_args())
    device = get_device(args.device)

    image_path = Path(args.image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    mask_path = Path(args.mask_path) if args.mask_path is not None else None
    if mask_path is not None and not mask_path.is_file():
        raise FileNotFoundError(f"Mask not found: {mask_path}")

    save_dir = Path(args.save_dir)
    pred_mask_dir = save_dir / "pred_mask"
    prob_map_dir = save_dir / "prob_map"
    overlay_dir = save_dir / "overlay"
    comparison_dir = save_dir / "comparison"

    checkpoint_path, checkpoint = load_checkpoint_file(args.checkpoint, device)
    model = build_model_from_checkpoint(checkpoint, config=args.model_config).to(device)
    load_checkpoint(model, checkpoint)
    model.eval()

    image_tensor, original_image = load_image(
        image_path,
        image_size=(args.image_size, args.image_size),
    )
    image_tensor = image_tensor.to(device)

    with torch.no_grad():
        pred_logits = model(image_tensor)

    original_width, original_height = original_image.size
    pred_logits = F.interpolate(
        pred_logits,
        size=(original_height, original_width),
        mode="bilinear",
        align_corners=False,
    )
    pred_logits = pred_logits.squeeze(0).cpu()

    output_name = f"{image_path.stem}.png"
    pred_mask_path = pred_mask_dir / output_name
    prob_map_path = prob_map_dir / output_name
    save_prediction_mask(pred_logits, pred_mask_path, threshold=args.threshold)
    save_probability_map(pred_logits, prob_map_path)

    pred_probs = torch.sigmoid(pred_logits)

    print(f"Device: {device}")
    print(f"Image: {image_path}")
    print(f"Checkpoint: {checkpoint_path}")
    print(
        "Probability stats: "
        f"min={pred_probs.min().item():.6f}, "
        f"max={pred_probs.max().item():.6f}, "
        f"mean={pred_probs.mean().item():.6f}"
    )
    print(f"Saved prediction mask: {pred_mask_path}")
    print(f"Saved probability map: {prob_map_path}")

    if mask_path is not None:
        gt_mask = Image.open(mask_path).convert("L")
        overlay_path = overlay_dir / output_name
        comparison_path = comparison_dir / output_name

        save_overlay(
            original_image,
            pred_logits,
            gt_mask,
            overlay_path,
            threshold=args.threshold,
        )
        save_comparison(
            original_image,
            gt_mask,
            pred_logits,
            comparison_path,
            threshold=args.threshold,
        )

        print(f"Saved overlay: {overlay_path}")
        print(f"Saved comparison: {comparison_path}")


if __name__ == "__main__":
    main()
