import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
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
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SimpleDecoder(nn.Module):
    """Simple decoder for DINOv2 feature maps.

    Input:
        features: [B, C, H_feat, W_feat]

    Output:
        mask_logits: [B, 1, H, W]
    """

    def __init__(
        self,
        in_channels=384,
        hidden_channels=256,
        out_channels=1,
        output_size=(512, 512),
    ):
        super().__init__()

        self.output_size = output_size

        self.decoder = nn.Sequential(
            ConvBNReLU(in_channels, hidden_channels),
            ConvBNReLU(hidden_channels, hidden_channels // 2),
            ConvBNReLU(hidden_channels // 2, hidden_channels // 4),
            nn.Conv2d(hidden_channels // 4, out_channels, kernel_size=1),
        )

    def forward(self, features, output_size=None):
        """Decode DINOv2 features into single-channel mask logits.

        Args:
            features: feature map from DINOv2Encoder, shaped [B, C, H_feat, W_feat].
            output_size: optional target size (H, W). If not provided, the
                decoder uses the default size configured in __init__.

        Returns:
            Single-channel mask logits shaped [B, 1, H, W].
        """
        target_size = output_size if output_size is not None else self.output_size

        logits = self.decoder(features)
        logits = F.interpolate(
            logits,
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )

        return logits
