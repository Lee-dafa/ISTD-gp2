import argparse
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from datasets.irstd_dataset import IRSTDDataset
from models.ablation_models import (
    build_model,
    freeze_backbone_if_needed,
    get_trainable_parameters,
)
from utils.config import load_config, to_plain_dict
from utils.losses import EdgeAuxLoss, build_loss
from utils.metrics import MetricTracker


def parse_args():
    parser = argparse.ArgumentParser(description="Train prior-guided DINOv2 for IRSTD.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--dataset-name", type=str, default=None)
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--train-index-file", type=str, default=None)
    parser.add_argument("--test-index-file", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--backbone-lr", type=float, default=None)
    parser.add_argument("--trainable-blocks", type=int, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--loss", type=str, default=None)
    parser.add_argument("--edge-aux", dest="edge_aux", action="store_true", default=None)
    parser.add_argument("--no-edge-aux", dest="edge_aux", action="store_false")
    parser.add_argument("--edge-width", type=int, default=None)
    parser.add_argument("--edge-loss-weight", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--save-interval", type=int, default=None)
    parser.add_argument("--save-last", dest="save_last", action="store_true", default=None)
    parser.add_argument("--no-save-last", dest="save_last", action="store_false")
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume training from a checkpoint, for example outputs/.../best.pth.",
    )
    parser.add_argument(
        "--keep-best-history",
        dest="keep_best_history",
        action="store_true",
        default=None,
    )
    parser.add_argument("--no-keep-best-history", dest="keep_best_history", action="store_false")
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None)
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
    args.model_config = to_plain_dict(config) if config is not None else None

    args.data_root = first_not_none(
        args.data_root,
        get_config_value(config, ("dataset", "root")),
        "dataset/NUDT-SIRST",
    )
    args.dataset_name = first_not_none(
        args.dataset_name,
        get_config_value(config, ("dataset", "name")),
        "NUDT-SIRST",
    )
    args.model_name = first_not_none(
        args.model_name,
        get_config_value(config, ("model", "name")),
        "prior_guided",
    )
    args.freeze_backbone = bool(
        first_not_none(get_config_value(config, ("model", "freeze_backbone")), True)
    )
    args.trainable_blocks = int(
        first_not_none(
            args.trainable_blocks,
            get_config_value(config, ("model", "trainable_blocks")),
            2,
        )
    )
    args.image_dir = first_not_none(
        get_config_value(config, ("dataset", "train_image_dir")),
        "images",
    )
    args.mask_dir = first_not_none(
        get_config_value(config, ("dataset", "train_mask_dir")),
        "masks",
    )
    args.test_image_dir = first_not_none(
        get_config_value(config, ("dataset", "test_image_dir")),
        args.image_dir,
    )
    args.test_mask_dir = first_not_none(
        get_config_value(config, ("dataset", "test_mask_dir")),
        args.mask_dir,
    )
    args.train_index_file = first_not_none(
        args.train_index_file,
        get_config_value(config, ("dataset", "train_index_file")),
        "img_idx/train_NUDT-SIRST.txt",
    )
    args.test_index_file = first_not_none(
        args.test_index_file,
        get_config_value(config, ("dataset", "test_index_file")),
        "img_idx/test_NUDT-SIRST.txt",
    )
    args.image_size = int(
        first_not_none(get_config_value(config, ("dataset", "image_size")), 512)
    )
    args.epochs = int(
        first_not_none(args.epochs, get_config_value(config, ("train", "epochs")), 200)
    )
    args.batch_size = int(
        first_not_none(args.batch_size, get_config_value(config, ("train", "batch_size")), 4)
    )
    args.eval_batch_size = int(
        first_not_none(
            args.eval_batch_size,
            get_config_value(config, ("eval", "batch_size")),
            1,
        )
    )
    args.lr = float(
        first_not_none(args.lr, get_config_value(config, ("train", "lr")), 1e-4)
    )
    args.backbone_lr = float(
        first_not_none(
            args.backbone_lr,
            get_config_value(config, ("train", "backbone_lr")),
            args.lr * 0.1,
        )
    )
    args.weight_decay = float(
        first_not_none(
            args.weight_decay,
            get_config_value(config, ("train", "weight_decay")),
            1e-4,
        )
    )
    args.loss = first_not_none(
        args.loss,
        get_config_value(config, ("train", "loss")),
        "BCEWithLogitsLoss",
    )
    args.edge_aux = bool(
        first_not_none(
            args.edge_aux,
            get_config_value(config, ("edge_aux", "enabled")),
            False,
        )
    )
    args.edge_width = int(
        first_not_none(
            args.edge_width,
            get_config_value(config, ("edge_aux", "width")),
            3,
        )
    )
    args.edge_loss_weight = float(
        first_not_none(
            args.edge_loss_weight,
            get_config_value(config, ("edge_aux", "loss_weight")),
            2.0,
        )
    )
    args.num_workers = int(
        first_not_none(
            args.num_workers,
            get_config_value(config, ("dataset", "num_workers")),
            0,
        )
    )
    args.save_interval = int(
        first_not_none(
            args.save_interval,
            get_config_value(config, ("train", "save_interval")),
            0,
        )
    )
    args.save_last = bool(
        first_not_none(
            args.save_last,
            get_config_value(config, ("train", "save_last")),
            False,
        )
    )
    args.keep_best_history = bool(
        first_not_none(
            args.keep_best_history,
            get_config_value(config, ("train", "keep_best_history")),
            False,
        )
    )
    args.resume = first_not_none(
        args.resume,
        get_config_value(config, ("train", "resume")),
        None,
    )
    args.eval_interval = int(
        first_not_none(
            args.eval_interval,
            get_config_value(config, ("train", "eval_interval")),
            20,
        )
    )
    args.log_interval = int(
        first_not_none(
            args.log_interval,
            get_config_value(config, ("log", "log_interval")),
            20,
        )
    )
    args.threshold = float(
        first_not_none(args.threshold, get_config_value(config, ("train", "threshold")), 0.5)
    )
    args.device = first_not_none(
        args.device,
        get_config_value(config, ("train", "device")),
        "auto",
    )

    project_save_dir = get_config_value(config, ("project", "save_dir"))
    config_save_dir = str(Path(project_save_dir) / "checkpoints") if project_save_dir else None
    args.save_dir = first_not_none(args.save_dir, config_save_dir, "checkpoints")

    return args


def get_device(device_arg):
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    device = torch.device(device_arg)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
    return device


def build_optimizer(model, head_lr, backbone_lr, weight_decay):
    backbone_params = []
    if hasattr(model, "encoder") and hasattr(model.encoder, "backbone"):
        backbone_params = [
            param
            for param in model.encoder.backbone.parameters()
            if param.requires_grad
        ]

    backbone_param_ids = {id(param) for param in backbone_params}
    head_params = [
        param
        for param in model.parameters()
        if param.requires_grad and id(param) not in backbone_param_ids
    ]

    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": backbone_lr})
    if head_params:
        param_groups.append({"params": head_params, "lr": head_lr})

    if not param_groups:
        raise RuntimeError("No trainable parameters found. Check model and freeze settings.")

    optimizer = torch.optim.AdamW(
        param_groups,
        weight_decay=weight_decay,
    )
    return optimizer, backbone_params, head_params


def build_dataset(args, split):
    if split == "train":
        image_dir = args.image_dir
        mask_dir = args.mask_dir
        index_file = args.train_index_file
    elif split == "test":
        image_dir = args.test_image_dir
        mask_dir = args.test_mask_dir
        index_file = args.test_index_file
    else:
        raise ValueError(f"Unknown split: {split}")

    return IRSTDDataset(
        root_dir=args.data_root,
        image_size=(args.image_size, args.image_size),
        image_dir=image_dir,
        mask_dir=mask_dir,
        index_file=index_file,
        return_edge=split == "train" and args.edge_aux,
        edge_width=args.edge_width,
    )


def unpack_batch(batch):
    if len(batch) == 4:
        images, masks, edge_masks, names = batch
        return images, masks, edge_masks, names
    if len(batch) == 3:
        images, masks, names = batch
        return images, masks, None, names
    raise ValueError(f"Expected batch with 3 or 4 items, got {len(batch)}.")


def forward_for_training(model, images, use_edge_aux):
    if not use_edge_aux:
        return model(images), None

    if not getattr(model, "supports_edge_aux", False):
        raise RuntimeError(
            "Edge auxiliary training requires a model with supports_edge_aux=True. "
            "Use --model-name prior_guided_optimized_edge or disable --edge-aux."
        )

    output = model(images, return_edge=True)
    if not isinstance(output, dict):
        raise RuntimeError("Edge auxiliary model must return a dict when return_edge=True.")
    if "mask_logits" not in output or "edge_logits" not in output:
        raise RuntimeError("Edge auxiliary output must contain mask_logits and edge_logits.")

    return output["mask_logits"], output["edge_logits"]


def evaluate(model, test_loader, device, threshold):
    model.eval()
    tracker = MetricTracker(threshold=threshold)

    with torch.no_grad():
        for batch in test_loader:
            images, masks, _, _ = unpack_batch(batch)
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            logits = model(images)
            tracker.update(logits, masks)

    return tracker.average()


def format_metrics(metrics):
    return (
        f"IoU={metrics['iou']:.4f}, "
        f"F1={metrics['f1']:.4f}, "
        f"Pd={metrics['pd']:.4f}, "
        f"Fa={metrics['fa']:.6f}"
    )


def checkpoint_filename(model_name, dataset_name, epoch, timestamp, prefix="ckpt"):
    return f"{prefix}_{model_name}_{dataset_name}_epoch{epoch:03d}_{timestamp}.pth"


def save_checkpoint(
    model,
    optimizer,
    epoch,
    train_loss,
    save_dir,
    model_name,
    dataset_name,
    loss_name,
    edge_aux_config=None,
    model_config=None,
    metrics=None,
    filename=None,
):
    save_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_name = filename or checkpoint_filename(
        model_name,
        dataset_name,
        epoch,
        timestamp,
    )
    checkpoint_path = save_dir / checkpoint_name

    torch.save(
        {
            "epoch": epoch,
            "train_loss": train_loss,
            "metrics": metrics,
            "dataset_name": dataset_name,
            "model_name": model_name,
            "model_class": model.__class__.__name__,
            "loss_name": loss_name,
            "edge_aux": edge_aux_config,
            "model_config": model_config,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        checkpoint_path,
    )
    print(f"Saved checkpoint: {checkpoint_path}")
    return checkpoint_path


def save_best_checkpoint(
    model,
    optimizer,
    epoch,
    train_loss,
    save_dir,
    model_name,
    dataset_name,
    loss_name,
    edge_aux_config,
    model_config,
    metrics,
    keep_best_history=False,
):
    best_path = save_checkpoint(
        model,
        optimizer,
        epoch,
        train_loss,
        save_dir,
        model_name,
        dataset_name,
        loss_name,
        edge_aux_config=edge_aux_config,
        model_config=model_config,
        metrics=metrics,
        filename="best.pth",
    )

    if keep_best_history:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        named_best = checkpoint_filename(
            model_name,
            dataset_name,
            epoch,
            timestamp,
            prefix="best",
        )
        save_checkpoint(
            model,
            optimizer,
            epoch,
            train_loss,
            save_dir,
            model_name,
            dataset_name,
            loss_name,
            edge_aux_config=edge_aux_config,
            model_config=model_config,
            metrics=metrics,
            filename=named_best,
        )

    return best_path


def load_resume_checkpoint(resume_path, device):
    checkpoint_path = Path(resume_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    if "model_state_dict" not in checkpoint:
        raise RuntimeError(
            "Resume checkpoint must contain model_state_dict. "
            f"Got keys: {sorted(checkpoint.keys())}"
        )

    return checkpoint_path, checkpoint


def move_optimizer_state_to_device(optimizer, device):
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def main():
    args = resolve_args(parse_args())
    device = get_device(args.device)

    resume_path = None
    resume_checkpoint = None
    if args.resume is not None:
        resume_path, resume_checkpoint = load_resume_checkpoint(args.resume, device)
        if args.model_config is None and resume_checkpoint.get("model_config") is not None:
            args.model_config = resume_checkpoint["model_config"]
        if args.model_name is None and resume_checkpoint.get("model_name") is not None:
            args.model_name = resume_checkpoint["model_name"]

    train_dataset = build_dataset(args, split="train")
    test_dataset = build_dataset(args, split="test")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = build_model(args.model_name, config=args.model_config).to(device)
    freeze_backbone_if_needed(
        model,
        freeze_backbone=args.freeze_backbone,
        trainable_blocks=args.trainable_blocks,
    )
    trainable_params = get_trainable_parameters(model)

    if not trainable_params:
        raise RuntimeError("No trainable parameters found. Check model and freeze settings.")

    mask_criterion = build_loss(args.loss)
    criterion = (
        EdgeAuxLoss(mask_criterion, edge_weight=args.edge_loss_weight)
        if args.edge_aux
        else mask_criterion
    )
    optimizer, backbone_params, head_params = build_optimizer(
        model,
        head_lr=args.lr,
        backbone_lr=args.backbone_lr,
        weight_decay=args.weight_decay,
    )

    save_dir = Path(args.save_dir)
    best_iou = -1.0
    edge_aux_config = {
        "enabled": args.edge_aux,
        "width": args.edge_width,
        "loss_weight": args.edge_loss_weight,
    }
    start_epoch = 1

    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model_state_dict"])
        if "optimizer_state_dict" in resume_checkpoint:
            try:
                optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
                move_optimizer_state_to_device(optimizer, device)
            except ValueError as exc:
                print(
                    "Skipped optimizer state because its parameter groups do not "
                    f"match the current fine-tuning setup: {exc}"
                )

        resumed_epoch = int(resume_checkpoint.get("epoch", 0))
        start_epoch = resumed_epoch + 1
        resume_metrics = resume_checkpoint.get("metrics") or {}
        if "iou" in resume_metrics:
            best_iou = float(resume_metrics["iou"])

        print(f"Resumed checkpoint: {resume_path}")
        print(f"Resumed from epoch: {resumed_epoch}")
        print(f"Next epoch: {start_epoch}")
        if best_iou >= 0.0:
            print(f"Resumed best IoU: {best_iou:.4f}")

    print(f"Device: {device}")
    print(f"Dataset: {args.dataset_name}")
    print(f"Dataset root: {args.data_root}")
    print(f"Train index: {args.train_index_file}")
    print(f"Test index: {args.test_index_file}")
    print(f"Train size: {len(train_dataset)}")
    print(f"Test size: {len(test_dataset)}")
    print(f"Training model: {args.model_name} ({model.__class__.__name__})")
    print(f"Loss: {args.loss} ({criterion.__class__.__name__})")
    print(
        "Edge auxiliary: "
        f"enabled={args.edge_aux}, width={args.edge_width}, "
        f"loss_weight={args.edge_loss_weight}"
    )
    print(f"Freeze DINOv2 backbone: {args.freeze_backbone}")
    print(
        "Trainable DINOv2 blocks: "
        f"{0 if args.freeze_backbone else args.trainable_blocks}"
    )
    print(
        f"Backbone parameters: {sum(param.numel() for param in backbone_params):,} "
        f"(lr={args.backbone_lr:g})"
    )
    print(
        f"Head parameters: {sum(param.numel() for param in head_params):,} "
        f"(lr={args.lr:g})"
    )
    print(f"Trainable parameters: {sum(param.numel() for param in trainable_params):,}")
    print(f"Batches per epoch: {len(train_loader)}")
    print(
        "Checkpoint saving: "
        f"save_interval={args.save_interval}, save_last={args.save_last}, "
        f"keep_best_history={args.keep_best_history}"
    )
    if args.log_interval > 0:
        print(f"Batch log interval: every {args.log_interval} batches")
    else:
        print("Batch log interval: disabled")

    if start_epoch > args.epochs:
        print(
            f"Nothing to train: resume checkpoint epoch is {start_epoch - 1}, "
            f"but target epochs is {args.epochs}."
        )
        return

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen_samples = 0
        epoch_start_time = time.time()

        for batch_idx, batch in enumerate(train_loader, start=1):
            images, masks, edge_masks, _ = unpack_batch(batch)
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            if edge_masks is not None:
                edge_masks = edge_masks.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            pred_masks, pred_edges = forward_for_training(
                model,
                images,
                use_edge_aux=args.edge_aux,
            )
            if args.edge_aux:
                if edge_masks is None:
                    raise RuntimeError("Edge auxiliary training requires edge masks.")
                loss = criterion(pred_masks, masks, pred_edges, edge_masks)
            else:
                loss = criterion(pred_masks, masks)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            seen_samples += images.size(0)

            should_log = args.log_interval > 0 and (
                batch_idx % args.log_interval == 0 or batch_idx == len(train_loader)
            )
            if should_log:
                elapsed = time.time() - epoch_start_time
                current_loss = running_loss / seen_samples
                print(
                    f"Epoch [{epoch}/{args.epochs}] "
                    f"Batch [{batch_idx}/{len(train_loader)}] "
                    f"Loss: {current_loss:.6f} "
                    f"Elapsed: {elapsed:.1f}s",
                    flush=True,
                )

        epoch_loss = running_loss / len(train_dataset)
        epoch_time = time.time() - epoch_start_time
        print(
            f"Epoch [{epoch}/{args.epochs}] Train Loss: {epoch_loss:.6f} "
            f"Time: {epoch_time:.1f}s"
        )

        should_eval = args.eval_interval > 0 and epoch % args.eval_interval == 0
        should_save = args.save_interval > 0 and epoch % args.save_interval == 0
        is_last_epoch = epoch == args.epochs

        metrics = None
        if should_eval or is_last_epoch:
            metrics = evaluate(model, test_loader, device, threshold=args.threshold)
            print(f"Test Metrics @ Epoch {epoch}: {format_metrics(metrics)}")

            if metrics["iou"] > best_iou:
                best_iou = metrics["iou"]
                best_path = save_best_checkpoint(
                    model,
                    optimizer,
                    epoch,
                    epoch_loss,
                    save_dir,
                    args.model_name,
                    args.dataset_name,
                    args.loss,
                    edge_aux_config,
                    args.model_config,
                    metrics,
                    keep_best_history=args.keep_best_history,
                )
                print(f"New best IoU: {best_iou:.4f}. Best checkpoint: {best_path}")

        if should_save or (is_last_epoch and args.save_last):
            save_checkpoint(
                model,
                optimizer,
                epoch,
                epoch_loss,
                save_dir,
                args.model_name,
                args.dataset_name,
                    args.loss,
                    edge_aux_config=edge_aux_config,
                    model_config=args.model_config,
                    metrics=metrics,
                )


if __name__ == "__main__":
    main()
