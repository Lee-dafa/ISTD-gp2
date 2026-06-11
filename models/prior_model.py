import torch
import torch.nn as nn

from models.dinov2_encoder import DINOv2Encoder
from models.dnanet_decoder import DNANetDecoder
from models.local_contrast_prior import LocalContrastPrior
from models.prior_guided_fusion import PriorGuidedFusion


class PriorGuidedModel(nn.Module):
    """Prior-guided IRSTD model.

    Structure:
        image -> DINOv2Encoder -> feature
        image -> LocalContrastPrior -> prior
        feature + prior -> PriorGuidedFusion
        fused feature -> DNANetDecoder -> mask logits
    """

    def __init__(
        self,
        encoder=None,
        prior=None,
        fusion=None,
        decoder=None,
    ):
        super().__init__()

        self.encoder = encoder if encoder is not None else DINOv2Encoder()
        self.prior = prior if prior is not None else LocalContrastPrior()
        self.fusion = fusion if fusion is not None else PriorGuidedFusion()
        self.decoder = decoder if decoder is not None else DNANetDecoder()

    def forward(self, image, return_prior=False):
        """Predict mask logits with local contrast prior guidance.

        Args:
            image: input tensor shaped [B, 3, H, W].
            return_prior: if True, also return the high-resolution prior map.

        Returns:
            pred_mask: single-channel mask logits shaped [B, 1, H, W].
            prior_map: optional prior map shaped [B, 1, H, W].
        """
        if image.ndim != 4:
            raise ValueError(f"Expected image shape [B, 3, H, W], got {tuple(image.shape)}")
        if image.shape[1] != 3:
            raise ValueError(f"Expected 3 input image channels, got {image.shape[1]}")

        output_size = image.shape[-2:]

        feature = self.encoder(image)
        gray_image = self._rgb_to_gray(image)
        prior_map = self.prior(gray_image)
        fused_feature = self.fusion(feature, prior_map)
        pred_mask = self.decoder(fused_feature, output_size=output_size)

        if return_prior:
            return pred_mask, prior_map
        return pred_mask

    @staticmethod
    def _rgb_to_gray(image):
        weights = image.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        return torch.sum(image * weights, dim=1, keepdim=True)
