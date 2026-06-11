import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1):
        super().__init__()

        padding = dilation * (kernel_size // 2)
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DenseConvBlock(nn.Module):
    """Dense convolution block for feature reuse."""

    def __init__(self, in_channels, growth_rate=64, num_layers=3):
        super().__init__()

        self.layers = nn.ModuleList()
        current_channels = in_channels
        for _ in range(num_layers):
            self.layers.append(ConvBNReLU(current_channels, growth_rate))
            current_channels += growth_rate

        self.out_channels = current_channels

    def forward(self, x):
        features = [x]
        for layer in self.layers:
            new_feature = layer(torch.cat(features, dim=1))
            features.append(new_feature)
        return torch.cat(features, dim=1)


class MultiScaleContextBlock(nn.Module):
    """Multi-scale context block using parallel dilated convolutions."""

    def __init__(self, in_channels, out_channels, dilations=(1, 2, 3)):
        super().__init__()

        self.branches = nn.ModuleList(
            [
                ConvBNReLU(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    dilation=dilation,
                )
                for dilation in dilations
            ]
        )
        self.fuse = ConvBNReLU(out_channels * len(dilations), out_channels, kernel_size=1)

    def forward(self, x):
        multi_scale_features = [branch(x) for branch in self.branches]
        return self.fuse(torch.cat(multi_scale_features, dim=1))


class UpsampleRefineBlock(nn.Module):
    """Upsample by 2x and refine features with convolution."""

    def __init__(self, channels):
        super().__init__()

        self.refine = nn.Sequential(
            ConvBNReLU(channels, channels),
            ConvBNReLU(channels, channels),
        )

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.refine(x)


class DNANetDecoder(nn.Module):
    """DNANet-style decoder for DINOv2 feature maps.

    This decoder is inspired by DNANet's dense feature reuse and multi-scale
    aggregation, adapted for a single DINOv2 feature map input.

    Input:
        features: [B, C, H_feat, W_feat]

    Output:
        mask_logits: [B, 1, H, W]
    """

    def __init__(
        self,
        in_channels=384,
        base_channels=128,
        growth_rate=64,
        num_dense_layers=3,
        out_channels=1,
        output_size=(512, 512),
        use_edge_head=False,
        use_local_fusion=False,
        local_channels=128,
        local_fusion_stage=1,
    ):
        super().__init__()

        self.output_size = output_size
        self.use_edge_head = use_edge_head
        self.use_local_fusion = use_local_fusion
        self.local_fusion_stage = local_fusion_stage

        self.input_projection = ConvBNReLU(in_channels, base_channels, kernel_size=1)
        self.context = MultiScaleContextBlock(base_channels, base_channels)
        self.dense = DenseConvBlock(
            base_channels,
            growth_rate=growth_rate,
            num_layers=num_dense_layers,
        )
        self.dense_projection = ConvBNReLU(
            self.dense.out_channels,
            base_channels,
            kernel_size=1,
        )

        self.refine_blocks = nn.ModuleList(
            [
                UpsampleRefineBlock(base_channels),
                UpsampleRefineBlock(base_channels),
                UpsampleRefineBlock(base_channels),
            ]
        )

        if self.use_local_fusion:
            if local_fusion_stage < 0 or local_fusion_stage >= len(self.refine_blocks):
                raise ValueError(
                    "local_fusion_stage must index one of the refine blocks."
                )
            self.local_projection = ConvBNReLU(
                local_channels,
                base_channels,
                kernel_size=1,
            )
            self.local_fusion = ConvBNReLU(
                base_channels * 2,
                base_channels,
                kernel_size=1,
            )

        self.prediction_head = nn.Sequential(
            ConvBNReLU(base_channels, base_channels // 2),
            nn.Conv2d(base_channels // 2, out_channels, kernel_size=1),
        )

        if self.use_edge_head:
            self.edge_head = nn.Sequential(
                ConvBNReLU(base_channels, base_channels // 2),
                nn.Conv2d(base_channels // 2, 1, kernel_size=1),
            )

    def forward(self, features, output_size=None, return_edge=False, local_feature=None):
        """Decode fused DINOv2 features into mask logits.

        Args:
            features: fused feature map shaped [B, C, H_feat, W_feat].
            output_size: optional target size (H, W). If omitted, use the
                default output size configured in __init__.
            return_edge: if True, also return edge logits from an auxiliary head.
            local_feature: optional high-resolution CNN detail feature.

        Returns:
            mask_logits shaped [B, 1, H, W], or a dict with mask and edge logits.
        """
        if return_edge and not self.use_edge_head:
            raise RuntimeError("return_edge=True requires DNANetDecoder(use_edge_head=True).")
        if local_feature is not None and not self.use_local_fusion:
            raise RuntimeError(
                "local_feature requires DNANetDecoder(use_local_fusion=True)."
            )

        target_size = output_size if output_size is not None else self.output_size

        x = self.input_projection(features)
        context = self.context(x)
        dense = self.dense(context)
        x = self.dense_projection(dense) + x

        for block_index, refine_block in enumerate(self.refine_blocks):
            x = refine_block(x)
            if (
                self.use_local_fusion
                and local_feature is not None
                and block_index == self.local_fusion_stage
            ):
                local = self.local_projection(local_feature)
                local = F.interpolate(
                    local,
                    size=x.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
                x = self.local_fusion(torch.cat([x, local], dim=1))

        logits = self.prediction_head(x)
        logits = F.interpolate(
            logits,
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )

        if return_edge:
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

        return logits
