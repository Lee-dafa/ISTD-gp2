import torch
import torch.nn as nn
import torch.nn.functional as F

from models.local_contrast_prior import LocalContrastPrior
from models.prior_guided_fusion import PriorGuidedFusion


class DirectPriorMultiplyAdapter(nn.Module):
    """Non-learnable prior modulation used for ablation experiments."""

    def forward(self, feature, prior):
        if feature.ndim != 4:
            raise ValueError(
                f"Expected feature shape [B, C, H, W], got {tuple(feature.shape)}"
            )
        if prior.ndim != 4 or prior.shape[1] != 1:
            raise ValueError(f"Expected prior shape [B, 1, H, W], got {tuple(prior.shape)}")

        prior = F.interpolate(
            prior,
            size=feature.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return feature * (1.0 + prior)


class IdentityPriorAdapter(nn.Module):
    """Keep the feature unchanged while still exposing the prior map."""

    def forward(self, feature, prior):
        return feature


class IPGFA(nn.Module):
    """Infrared prior-guided feature adaptation module.

    The module is intentionally split into two conceptual parts:

        IPG: image -> infrared prior map
        PGA: feature + prior map -> adapted feature

    This makes the same module usable for DINOv2 features in the main network
    and for CNN features in later plug-in experiments.
    """

    def __init__(
        self,
        feature_channels=384,
        prior_kernel_size=(3, 5, 7, 11),
        prior_normalize_mode="robust",
        prior_learnable_weights=True,
        prior_contrast_mode="abs",
        prior_hidden_channels=32,
        adapter_mode="bidirectional_residual",
        bidirectional=True,
        initial_modulation=0.5,
        prior=None,
        adapter=None,
    ):
        super().__init__()

        self.prior = prior if prior is not None else LocalContrastPrior(
            kernel_size=prior_kernel_size,
            contrast_mode=prior_contrast_mode,
            normalize_mode=prior_normalize_mode,
            learnable_weights=prior_learnable_weights,
        )
        self.adapter_mode = adapter_mode
        self.adapter = adapter if adapter is not None else self._build_adapter(
            feature_channels=feature_channels,
            prior_hidden_channels=prior_hidden_channels,
            adapter_mode=adapter_mode,
            bidirectional=bidirectional,
            initial_modulation=initial_modulation,
        )

    def forward(self, image, feature, return_prior=True):
        """Adapt a feature map with an infrared prior computed from the image.

        Args:
            image: input image shaped [B, 3, H, W] or grayscale [B, 1, H, W].
            feature: intermediate feature map shaped [B, C, Hf, Wf].
            return_prior: if True, return both adapted feature and prior map.

        Returns:
            adapted_feature, prior_map when return_prior=True; otherwise
            adapted_feature.
        """
        prior_input = self._to_prior_input(image)
        prior_map = self.prior(prior_input)
        adapted_feature = self.adapter(feature, prior_map)

        if return_prior:
            return adapted_feature, prior_map
        return adapted_feature

    @staticmethod
    def _to_prior_input(image):
        if image.ndim != 4:
            raise ValueError(f"Expected image shape [B, C, H, W], got {tuple(image.shape)}")

        if image.shape[1] == 1:
            return image
        if image.shape[1] != 3:
            raise ValueError(
                "IPGFA can build a prior from 1-channel grayscale or 3-channel RGB "
                f"images, got {image.shape[1]} channels."
            )

        weights = image.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        return torch.sum(image * weights, dim=1, keepdim=True)

    @staticmethod
    def _build_adapter(
        feature_channels,
        prior_hidden_channels,
        adapter_mode,
        bidirectional,
        initial_modulation,
    ):
        normalized = adapter_mode.lower().replace("-", "_")
        if normalized in {"none", "identity"}:
            return IdentityPriorAdapter()
        if normalized in {"direct", "direct_multiply", "prior_direct_multiply"}:
            return DirectPriorMultiplyAdapter()
        if normalized in {"residual", "spatial_gate", "learned"}:
            return PriorGuidedFusion(
                feature_channels=feature_channels,
                prior_hidden_channels=prior_hidden_channels,
                bidirectional=False,
                initial_modulation=initial_modulation,
            )
        if normalized in {"bidirectional", "bidirectional_residual", "bidir"}:
            return PriorGuidedFusion(
                feature_channels=feature_channels,
                prior_hidden_channels=prior_hidden_channels,
                bidirectional=True if bidirectional is None else bidirectional,
                initial_modulation=initial_modulation,
            )

        raise ValueError(
            "Unknown IPGFA adapter_mode: "
            f"{adapter_mode}. Valid modes: none, direct_multiply, residual, "
            "bidirectional_residual."
        )
