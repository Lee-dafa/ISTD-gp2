import torch.nn as nn

from models.dnanet_decoder import ConvBNReLU


class LocalDetailBranch(nn.Module):
    """Lightweight high-resolution CNN branch for local detail preservation.

    The legacy path returns an output-stride-4 feature. Pyramid mode additionally
    returns an output-stride-8 feature for top-down FPN fusion.
    """

    def __init__(
        self,
        in_channels=3,
        out_channels=128,
        pyramid_channels=192,
        return_pyramid=False,
    ):
        super().__init__()

        self.return_pyramid = return_pyramid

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
        self.down3 = None
        if self.return_pyramid:
            self.down3 = nn.Sequential(
                ConvBNReLU(out_channels, pyramid_channels),
                nn.Conv2d(
                    pyramid_channels,
                    pyramid_channels,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    bias=False,
                ),
                nn.BatchNorm2d(pyramid_channels),
                nn.ReLU(inplace=True),
                ConvBNReLU(pyramid_channels, pyramid_channels),
            )

    def forward(self, image):
        x = self.stem(image)
        x = self.down1(x)
        feature_l4 = self.down2(x)
        if not self.return_pyramid:
            return feature_l4

        feature_l8 = self.down3(feature_l4)
        return {
            "l4": feature_l4,
            "l8": feature_l8,
        }
