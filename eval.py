import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from datasets.irstd_dataset import IRSTDDataset
from models.ablation_models import build_model, freeze_backbone_if_needed
from utils.config import load_config, to_plain_dict
from utils.metrics import MetricTracker


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate PriorGuidedModel for IRSTD.")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file, for example configs/config.yaml.",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Test dataset root. Expected layout: data-root/images and data-root/masks.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Checkpoint path. Default: checkpoints/best.pth.",
    )
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--test-index-file", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=None, help="Evaluation batch size.")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Number of DataLoader workers. Use 0 on Windows if unsure.",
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
    args.checkpoint = first_not_none(
        args.checkpoint,
        get_config_value(config, ("eval", "checkpoint")),
        "checkpoints/best.pth",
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
    args.threshold = float(
        first_not_none(args.threshold, get_config_value(config, ("eval", "threshold")), 0.5)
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
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "You can pass an existing checkpoint, for example:\n"
            "  python eval.py --checkpoint checkpoints/prior_guided_epoch_050.pth"
        )

    return torch.load(checkpoint_path, map_location=device)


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

    dataset = IRSTDDataset(
        root_dir=args.data_root,
        image_size=(args.image_size, args.image_size),
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        index_file=args.test_index_file,
    )
    test_loader = DataLoader(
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
    print(f"Evaluation model: {model_name}")
    model_config = checkpoint.get("model_config") or args.model_config
    model = build_model(model_name, config=model_config).to(device)
    freeze_backbone_if_needed(model, freeze_backbone=args.freeze_backbone)
    load_checkpoint(model, checkpoint)
    model.eval()

    metric_tracker = MetricTracker(threshold=args.threshold)

    with torch.no_grad():
        for images, masks, _ in test_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            logits = model(images)
            metric_tracker.update(logits, masks)

    metrics = metric_tracker.average()
    print("========== Evaluation Results ==========")
    print(f"IoU: {metrics['iou']:.4f}")
    print(f"F1: {metrics['f1']:.4f}")
    print(f"Pd: {metrics['pd']:.4f}")
    print(f"Fa: {metrics['fa']:.4f}")
    print("=======================================")


if __name__ == "__main__":
    main()
