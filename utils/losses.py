import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        probs = probs.flatten(start_dim=1)
        targets = targets.flatten(start_dim=1)

        intersection = (probs * targets).sum(dim=1)
        denominator = probs.sum(dim=1) + targets.sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        return 1.0 - dice.mean()


class BCEWithDiceLoss(nn.Module):
    def __init__(self, bce_weight=1.0, dice_weight=1.0, smooth=1.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss(smooth=smooth)

    def forward(self, logits, targets):
        return (
            self.bce_weight * self.bce(logits, targets)
            + self.dice_weight * self.dice(logits, targets)
        )


class EdgeAuxLoss(nn.Module):
    def __init__(self, mask_loss, edge_weight=2.0):
        super().__init__()
        self.mask_loss = mask_loss
        self.edge_weight = edge_weight
        self.edge_loss = nn.BCEWithLogitsLoss()

    def forward(self, mask_logits, mask_targets, edge_logits=None, edge_targets=None):
        loss = self.mask_loss(mask_logits, mask_targets)
        if edge_logits is None or edge_targets is None:
            return loss

        return loss + self.edge_weight * self.edge_loss(edge_logits, edge_targets)


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        loss = alpha_t * torch.pow(1.0 - p_t, self.gamma) * bce
        return loss.mean()


class BCEWithFocalLoss(nn.Module):
    def __init__(self, bce_weight=1.0, focal_weight=1.0, alpha=0.25, gamma=2.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.focal_weight = focal_weight
        self.bce = nn.BCEWithLogitsLoss()
        self.focal = FocalLoss(alpha=alpha, gamma=gamma)

    def forward(self, logits, targets):
        return (
            self.bce_weight * self.bce(logits, targets)
            + self.focal_weight * self.focal(logits, targets)
        )


class TverskyLoss(nn.Module):
    def __init__(self, alpha=0.3, beta=0.7, smooth=1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        probs = probs.flatten(start_dim=1)
        targets = targets.flatten(start_dim=1)

        tp = (probs * targets).sum(dim=1)
        fp = (probs * (1.0 - targets)).sum(dim=1)
        fn = ((1.0 - probs) * targets).sum(dim=1)
        score = (tp + self.smooth) / (
            tp + self.alpha * fp + self.beta * fn + self.smooth
        )
        return 1.0 - score.mean()


class FocalTverskyLoss(nn.Module):
    def __init__(self, alpha=0.3, beta=0.7, gamma=0.75, smooth=1.0):
        super().__init__()
        self.tversky = TverskyLoss(alpha=alpha, beta=beta, smooth=smooth)
        self.gamma = gamma

    def forward(self, logits, targets):
        tversky_loss = self.tversky(logits, targets)
        return torch.pow(tversky_loss, self.gamma)


def build_loss(loss_name):
    normalized = loss_name.lower().replace("_", "").replace("-", "")

    if normalized in {"bce", "bcewithlogits", "bcewithlogitsloss"}:
        return nn.BCEWithLogitsLoss()
    if normalized in {"dice", "diceloss"}:
        return DiceLoss()
    if normalized in {"bcedice", "bcewithdice", "bcewithdiceloss"}:
        return BCEWithDiceLoss()
    if normalized in {"focal", "focalloss"}:
        return FocalLoss()
    if normalized in {"bcefocal", "bcewithfocal", "bcewithfocalloss"}:
        return BCEWithFocalLoss()
    if normalized in {"tversky", "tverskyloss"}:
        return TverskyLoss()
    if normalized in {"focaltversky", "focaltverskyloss"}:
        return FocalTverskyLoss()

    valid_names = [
        "BCEWithLogitsLoss",
        "BCEWithDiceLoss",
        "BCEWithFocalLoss",
        "DiceLoss",
        "FocalLoss",
        "TverskyLoss",
        "FocalTverskyLoss",
    ]
    raise ValueError(
        f"Unknown loss: {loss_name}. Valid names: {', '.join(valid_names)}"
    )
