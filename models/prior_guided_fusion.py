import torch
import torch.nn as nn
import torch.nn.functional as F


class PriorGuidedFusion(nn.Module):
    """Fuse DINOv2 features with an infrared prior map.

    The prior map is resized to the DINOv2 feature size, then projected into a
    channel-wise gate. The gate highlights feature responses at prior-indicated
    target-like regions while preserving the original feature through residual
    modulation.
    """

    def __init__(
        self,
        feature_channels=384,
        prior_hidden_channels=32,
        bidirectional=False,
        initial_modulation=0.5,
    ):
        super().__init__()

        self.bidirectional = bidirectional
        gate_layers = [
            nn.Conv2d(1, prior_hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(prior_hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(prior_hidden_channels, feature_channels, kernel_size=1),
        ]
        if not self.bidirectional:
            gate_layers.append(nn.Sigmoid())
        self.prior_gate = nn.Sequential(*gate_layers)

        if self.bidirectional:
            initial_modulation = min(max(initial_modulation, 1e-4), 1.0 - 1e-4)
            self.modulation_logit = nn.Parameter(
                torch.logit(torch.tensor(float(initial_modulation)))
            )

        self.refine = nn.Sequential(
            nn.Conv2d(
                feature_channels,
                feature_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(feature_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, feature, prior):
        """Apply prior-guided residual modulation.

        Args:
            feature: DINOv2 feature map shaped [B, C, Hf, Wf].
            prior: prior map shaped [B, 1, H, W].

        Returns:
            fused_feature: feature map shaped [B, C, Hf, Wf].
        """
        if feature.ndim != 4:
            raise ValueError(
                f"Expected feature shape [B, C, H, W], got {tuple(feature.shape)}"
            )
        if prior.ndim != 4 or prior.shape[1] != 1:
            raise ValueError(
                f"Expected prior shape [B, 1, H, W], got {tuple(prior.shape)}"
            )
        if feature.shape[0] != prior.shape[0]:
            raise ValueError(
                f"Feature batch size {feature.shape[0]} does not match "
                f"prior batch size {prior.shape[0]}"
            )

        prior = F.interpolate(
            prior,
            size=feature.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        gate = self.prior_gate(prior)
        if self.bidirectional:
            modulation = torch.sigmoid(self.modulation_logit)
            fused_feature = feature * (1.0 + modulation * torch.tanh(gate))
        else:
            fused_feature = feature * (1.0 + gate)
        fused_feature = self.refine(fused_feature)

        return fused_feature
