import torch.nn as nn

from models.dnanet_decoder import ConvBNReLU


class LocalDetailBranch(nn.Module):
    """Lightweight high-resolution CNN branch for local detail preservation.

    The branch keeps features at output stride 4, so a 512x512 input produces
    a 128x128 feature map. It complements DINOv2's low-resolution patch tokens
    with local edges, bright spots, and small target shape cues.
    """

    def __init__(self, in_channels=3, out_channels=128):
        super().__init__()

        self.stem = nn.Sequential(
            ConvBNReLU(in_channels, 32),
            ConvBNReLU(32, 32),
        )
        self.down1 = nn.Sequential(
            ConvBNReLU(32, 64, kernel_size=3, dilation=1),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.down2 = nn.Sequential(
            ConvBNReLU(64, out_channels),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            ConvBNReLU(out_channels, out_channels),
        )

    def forward(self, image):
        x = self.stem(image)
        x = self.down1(x)
        x = self.down2(x)
        return x
