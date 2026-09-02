import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path


class DINOv2Encoder(nn.Module):
    """DINOv2 ViT-S/14 encoder with optional partial fine-tuning.

    Input:
        x: Tensor with shape [B, 3, H, W]

    Output:
        A final feature map, or a tuple of intermediate feature maps when
        ``out_indices`` is configured. All maps have shape
        [B, C, ceil(H/14), ceil(W/14)].
    """

    def __init__(
        self,
        model_name="dinov2_vits14",
        normalize=True,
        repo_or_dir="facebookresearch/dinov2",
        source="github",
        trainable_blocks=0,
        out_indices=None,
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
        self.out_indices = self._validate_out_indices(out_indices)
        self.set_trainable_blocks(trainable_blocks)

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

    def set_trainable_blocks(self, num_blocks):
        """Freeze DINOv2 except for its last ``num_blocks`` transformer blocks."""
        total_blocks = len(self.backbone.blocks)
        if num_blocks < 0 or num_blocks > total_blocks:
            raise ValueError(
                f"trainable_blocks must be between 0 and {total_blocks}, "
                f"got {num_blocks}."
            )

        self.trainable_blocks = num_blocks
        for param in self.backbone.parameters():
            param.requires_grad = False

        if num_blocks > 0:
            for block in self.backbone.blocks[-num_blocks:]:
                for param in block.parameters():
                    param.requires_grad = True

            if hasattr(self.backbone, "norm"):
                for param in self.backbone.norm.parameters():
                    param.requires_grad = True

        self.train(self.training)

    def _validate_out_indices(self, out_indices):
        if out_indices is None:
            return None

        indices = tuple(int(index) for index in out_indices)
        total_blocks = len(self.backbone.blocks)
        if not indices:
            raise ValueError("out_indices must contain at least one block index.")
        if len(set(indices)) != len(indices):
            raise ValueError(f"out_indices contains duplicate values: {indices}")
        if tuple(sorted(indices)) != indices:
            raise ValueError(f"out_indices must be in ascending order, got {indices}.")
        if indices[0] < 0 or indices[-1] >= total_blocks:
            raise ValueError(
                f"out_indices must be between 0 and {total_blocks - 1}, "
                f"got {indices}."
            )
        return indices

    def train(self, mode=True):
        super().train(mode)

        # Keep frozen blocks deterministic while allowing the selected tail
        # blocks to use their normal training behavior.
        self.backbone.eval()
        if mode and self.trainable_blocks > 0:
            for block in self.backbone.blocks[-self.trainable_blocks:]:
                block.train()
            if hasattr(self.backbone, "norm"):
                self.backbone.norm.train()

        return self

    def _extract_backbone_features(self, x):
        if self.out_indices is None:
            return self.backbone.forward_features(x)
        return self.backbone.get_intermediate_layers(
            x,
            n=self.out_indices,
            reshape=True,
            return_class_token=False,
            norm=True,
        )

    def forward(self, x):
        """Extract final or intermediate patch-level DINOv2 features.

        Steps:
            1. Validate the input shape [B, 3, H, W].
            2. Optionally apply ImageNet normalization required by DINOv2.
            3. Run DINOv2 with gradients when tail blocks are trainable.
            4. Return selected intermediate maps when out_indices is configured.
            5. Otherwise reshape final patch tokens to [B, C, H/14, W/14].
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

        if self.trainable_blocks == 0:
            with torch.no_grad():
                features = self._extract_backbone_features(x)
        else:
            features = self._extract_backbone_features(x)

        if self.out_indices is not None:
            expected_size = (
                padded_height // self.patch_size,
                padded_width // self.patch_size,
            )
            for index, feature_map in zip(self.out_indices, features):
                if feature_map.shape[-2:] != expected_size:
                    raise RuntimeError(
                        f"DINOv2 block {index} returned spatial size "
                        f"{tuple(feature_map.shape[-2:])}, expected {expected_size}."
                    )
            return features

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
