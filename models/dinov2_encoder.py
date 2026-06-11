import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path


class DINOv2Encoder(nn.Module):
    """Frozen DINOv2 ViT-S/14 encoder.

    Input:
        x: Tensor with shape [B, 3, H, W]

    Output:
        feature_map: Tensor with shape [B, C, ceil(H/14), ceil(W/14)]. If H or W
        is not divisible by 14, the input is padded inside this encoder before
        being sent to DINOv2.
    """

    def __init__(
        self,
        model_name="dinov2_vits14",
        normalize=True,
        repo_or_dir="facebookresearch/dinov2",
        source="github",
    ):
        super().__init__()

        self.model_name = model_name
        self.patch_size = 14
        self.normalize = normalize

        self.backbone = self._load_backbone(
            repo_or_dir=repo_or_dir,
            model_name=model_name,
            source=source,
        )
        self.backbone.eval()
        for param in self.backbone.parameters():
            param.requires_grad = False

        if self.normalize:
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            self.register_buffer("mean", mean)
            self.register_buffer("std", std)

    def _load_backbone(self, repo_or_dir, model_name, source):
        """Load DINOv2, preferring an existing local torch hub cache."""
        cached_repo = self._resolve_cached_repo(repo_or_dir)
        if cached_repo is not None:
            return torch.hub.load(
                str(cached_repo),
                model_name,
                source="local",
                trust_repo=True,
            )

        return torch.hub.load(
            repo_or_dir,
            model_name,
            source=source,
            trust_repo=True,
            skip_validation=True,
        )

    @staticmethod
    def _resolve_cached_repo(repo_or_dir):
        repo_path = Path(repo_or_dir)
        if repo_path.exists():
            return repo_path

        if repo_or_dir != "facebookresearch/dinov2":
            return None

        hub_dir = Path(torch.hub.get_dir())
        candidates = [
            hub_dir / "facebookresearch_dinov2_main",
            hub_dir / "facebookresearch_dinov2_master",
        ]
        for candidate in candidates:
            if (candidate / "hubconf.py").is_file():
                return candidate

        return None

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x):
        """Extract patch-level DINOv2 features and reshape them to a map.

        Steps:
            1. Validate the input shape [B, 3, H, W].
            2. Optionally apply ImageNet normalization required by DINOv2.
            3. Run frozen DINOv2 with forward_features().
            4. Read x_norm_patchtokens with shape [B, N, C].
            5. Reshape patch tokens to [B, C, H/14, W/14].
        """
        if x.ndim != 4:
            raise ValueError(f"Expected input shape [B, 3, H, W], got {tuple(x.shape)}")
        if x.shape[1] != 3:
            raise ValueError(f"Expected 3 input channels, got {x.shape[1]}")

        _, _, height, width = x.shape

        if self.normalize:
            x = (x - self.mean) / self.std

        pad_height = (self.patch_size - height % self.patch_size) % self.patch_size
        pad_width = (self.patch_size - width % self.patch_size) % self.patch_size
        if pad_height > 0 or pad_width > 0:
            x = F.pad(x, (0, pad_width, 0, pad_height), mode="constant", value=0.0)

        padded_height = height + pad_height
        padded_width = width + pad_width

        with torch.no_grad():
            features = self.backbone.forward_features(x)

        patch_tokens = features["x_norm_patchtokens"]
        batch_size, num_patches, channels = patch_tokens.shape

        feature_height = padded_height // self.patch_size
        feature_width = padded_width // self.patch_size
        expected_patches = feature_height * feature_width

        if num_patches != expected_patches:
            raise RuntimeError(
                "Cannot reshape DINOv2 patch tokens to feature map: "
                f"got {num_patches} tokens, expected {expected_patches} "
                f"from padded input size {padded_height}x{padded_width} "
                f"and patch size {self.patch_size}."
            )

        feature_map = patch_tokens.reshape(
            batch_size, feature_height, feature_width, channels
        )
        feature_map = feature_map.permute(0, 3, 1, 2).contiguous()

        return feature_map
