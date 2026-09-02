import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.dnanet_decoder import DenseConvBlock, MultiScaleContextBlock


def _group_count(channels):
    for groups in (32, 16, 8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class ConvGNAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                bias=False,
            ),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class DinoLocalHybridFPN(nn.Module):
    """Fuse DINOv2 depth features and local spatial pyramid features."""

    def __init__(
        self,
        dino_channels=384,
        dino_levels=4,
        fpn_channels=128,
        local_l4_channels=128,
        local_l8_channels=192,
        enable_spatial_pyramid=True,
    ):
        super().__init__()

        self.dino_channels = dino_channels
        self.dino_levels = dino_levels
        self.fpn_channels = fpn_channels
        self.enable_spatial_pyramid = enable_spatial_pyramid

        self.dino_projections = nn.ModuleList(
            [
                ConvGNAct(dino_channels, fpn_channels, kernel_size=1)
                for _ in range(dino_levels)
            ]
        )
        self.depth_fusion = nn.Sequential(
            ConvGNAct(fpn_channels * dino_levels, dino_channels, kernel_size=1),
            ConvGNAct(dino_channels, dino_channels, kernel_size=3),
        )

        self.p14_projection = ConvGNAct(
            dino_channels,
            fpn_channels,
            kernel_size=1,
        )
        self.local_l8_projection = ConvGNAct(
            local_l8_channels,
            fpn_channels,
            kernel_size=1,
        )
        self.local_l4_projection = ConvGNAct(
            local_l4_channels,
            fpn_channels,
            kernel_size=1,
        )
        self.fuse_l8 = nn.Sequential(
            ConvGNAct(fpn_channels * 2, fpn_channels, kernel_size=1),
            ConvGNAct(fpn_channels, fpn_channels, kernel_size=3),
        )
        self.fuse_l4 = nn.Sequential(
            ConvGNAct(fpn_channels * 2, fpn_channels, kernel_size=1),
            ConvGNAct(fpn_channels, fpn_channels, kernel_size=3),
        )

        if not self.enable_spatial_pyramid:
            spatial_modules = (
                self.p14_projection,
                self.local_l8_projection,
                self.local_l4_projection,
                self.fuse_l8,
                self.fuse_l4,
            )
            for module in spatial_modules:
                for param in module.parameters():
                    param.requires_grad = False

    def fuse_dino(self, features):
        if not isinstance(features, (tuple, list)):
            raise TypeError("Multi-level DINO features must be a tuple or list.")
        if len(features) != self.dino_levels:
            raise ValueError(
                f"Expected {self.dino_levels} DINO levels, got {len(features)}."
            )

        reference_size = features[0].shape[-2:]
        projected = []
        for level, (feature, projection) in enumerate(
            zip(features, self.dino_projections)
        ):
            if feature.ndim != 4:
                raise ValueError(
                    f"DINO level {level} must be BCHW, got {tuple(feature.shape)}."
                )
            if feature.shape[1] != self.dino_channels:
                raise ValueError(
                    f"DINO level {level} has {feature.shape[1]} channels, "
                    f"expected {self.dino_channels}."
                )
            if feature.shape[-2:] != reference_size:
                raise ValueError("All DINO depth features must share a spatial size.")
            projected.append(projection(feature))

        return self.depth_fusion(torch.cat(projected, dim=1))

    def build_pyramid(self, dino_feature, local_features, output_size):
        if not self.enable_spatial_pyramid:
            raise RuntimeError("Spatial pyramid construction is disabled for this neck.")
        if dino_feature.ndim != 4:
            raise ValueError(
                f"Expected fused DINO feature in BCHW format, got {dino_feature.shape}."
            )

        p14 = self.p14_projection(dino_feature)

        if local_features is None:
            height, width = output_size
            l8_size = (math.ceil(height / 8), math.ceil(width / 8))
            l4_size = (math.ceil(height / 4), math.ceil(width / 4))
            local_l8 = None
            local_l4 = None
        else:
            if not isinstance(local_features, dict):
                raise TypeError("Hybrid FPN local features must be a dictionary.")
            if "l4" not in local_features or "l8" not in local_features:
                raise KeyError("Hybrid FPN requires local features named l4 and l8.")
            local_l4 = self.local_l4_projection(local_features["l4"])
            local_l8 = self.local_l8_projection(local_features["l8"])
            l8_size = local_l8.shape[-2:]
            l4_size = local_l4.shape[-2:]

        up_l8 = F.interpolate(
            p14,
            size=l8_size,
            mode="bilinear",
            align_corners=False,
        )
        if local_l8 is None:
            local_l8 = torch.zeros_like(up_l8)
        p8 = self.fuse_l8(torch.cat([up_l8, local_l8], dim=1))

        up_l4 = F.interpolate(
            p8,
            size=l4_size,
            mode="bilinear",
            align_corners=False,
        )
        if local_l4 is None:
            local_l4 = torch.zeros_like(up_l4)
        p4 = self.fuse_l4(torch.cat([up_l4, local_l4], dim=1))

        return {
            "p14": p14,
            "p8": p8,
            "p4": p4,
        }


class HybridFPNDecoder(nn.Module):
    """Decode P14/P8/P4 features with dense context and skip refinement."""

    def __init__(
        self,
        channels=128,
        growth_rate=64,
        num_dense_layers=3,
        out_channels=1,
        output_size=(512, 512),
        use_edge_head=False,
    ):
        super().__init__()

        self.output_size = output_size
        self.use_edge_head = use_edge_head
        self.context = MultiScaleContextBlock(channels, channels)
        self.dense = DenseConvBlock(
            channels,
            growth_rate=growth_rate,
            num_layers=num_dense_layers,
        )
        self.dense_projection = ConvGNAct(
            self.dense.out_channels,
            channels,
            kernel_size=1,
        )
        self.fuse_p8 = nn.Sequential(
            ConvGNAct(channels * 2, channels, kernel_size=1),
            ConvGNAct(channels, channels, kernel_size=3),
        )
        self.fuse_p4 = nn.Sequential(
            ConvGNAct(channels * 2, channels, kernel_size=1),
            ConvGNAct(channels, channels, kernel_size=3),
        )
        self.prediction_head = nn.Sequential(
            ConvGNAct(channels, channels // 2, kernel_size=3),
            nn.Conv2d(channels // 2, out_channels, kernel_size=1),
        )
        if self.use_edge_head:
            self.edge_head = nn.Sequential(
                ConvGNAct(channels, channels // 2, kernel_size=3),
                nn.Conv2d(channels // 2, 1, kernel_size=1),
            )

    def forward(self, pyramid, output_size=None, return_edge=False):
        if return_edge and not self.use_edge_head:
            raise RuntimeError(
                "return_edge=True requires HybridFPNDecoder(use_edge_head=True)."
            )
        if not isinstance(pyramid, dict):
            raise TypeError("HybridFPNDecoder expects a feature dictionary.")
        missing = {"p14", "p8", "p4"}.difference(pyramid)
        if missing:
            raise KeyError(f"Missing pyramid features: {sorted(missing)}")

        target_size = output_size if output_size is not None else self.output_size
        p14 = pyramid["p14"]
        p8 = pyramid["p8"]
        p4 = pyramid["p4"]

        context = self.context(p14)
        dense = self.dense(context)
        x = self.dense_projection(dense) + p14
        x = F.interpolate(
            x,
            size=p8.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        x = self.fuse_p8(torch.cat([x, p8], dim=1))
        x = F.interpolate(
            x,
            size=p4.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        x = self.fuse_p4(torch.cat([x, p4], dim=1))

        logits = self.prediction_head(x)
        logits = F.interpolate(
            logits,
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )
        if not return_edge:
            return logits

        edge_logits = self.edge_head(x)
        edge_logits = F.interpolate(
            edge_logits,
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )
        return {
            "mask_logits": logits,
            "edge_logits": edge_logits,
        }
