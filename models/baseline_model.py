import torch.nn as nn

from models.dinov2_encoder import DINOv2Encoder
from models.simple_decoder import SimpleDecoder


class BaselineModel(nn.Module):
    """Baseline IRSTD model: image -> DINOv2Encoder -> SimpleDecoder -> mask logits."""

    def __init__(self, encoder=None, decoder=None):
        super().__init__()

        self.encoder = encoder if encoder is not None else DINOv2Encoder()
        self.decoder = decoder if decoder is not None else SimpleDecoder()

    def forward(self, image):
        """Predict single-channel mask logits from an input image.

        Args:
            image: Input tensor shaped [B, 3, H, W].

        Returns:
            pred_mask: Single-channel mask logits shaped [B, 1, H, W].
        """
        output_size = image.shape[-2:]

        features = self.encoder(image)
        pred_mask = self.decoder(features, output_size=output_size)

        return pred_mask
