import torch.nn as nn

from models.dinov2_encoder import DINOv2Encoder
from models.ipgfa import IPGFA
from models.local_detail_branch import LocalDetailBranch
from models.tiny_target_decoder import TinyTargetDecoder


class IPPFNet(nn.Module):
    """Infrared Prior Prompted Foundation Network.

    Structure:
        image -> DINOv2Encoder -> foundation feature
        image + foundation feature -> IPGFA -> adapted foundation feature + prior
        image -> LocalDetailBranch -> local detail feature
        adapted feature + local detail feature -> TinyTargetDecoder -> mask logits
    """

    supports_edge_aux = True

    def __init__(
        self,
        encoder=None,
        ipgfa=None,
        local_branch=None,
        decoder=None,
        feature_channels=384,
        local_channels=128,
        use_ipgfa=True,
        use_local_detail=True,
        use_edge_head=True,
        local_fusion_stage=1,
        decoder_base_channels=128,
        decoder_growth_rate=64,
        decoder_num_dense_layers=3,
    ):
        super().__init__()

        self.encoder = encoder if encoder is not None else DINOv2Encoder()
        self.use_ipgfa = use_ipgfa
        self.ipgfa = None
        if self.use_ipgfa:
            self.ipgfa = ipgfa if ipgfa is not None else IPGFA(
                feature_channels=feature_channels,
            )
        self.use_local_detail = use_local_detail
        self.supports_edge_aux = use_edge_head

        if self.use_local_detail:
            self.local_branch = (
                local_branch
                if local_branch is not None
                else LocalDetailBranch(out_channels=local_channels)
            )
        else:
            self.local_branch = None

        self.decoder = decoder if decoder is not None else TinyTargetDecoder(
            in_channels=feature_channels,
            base_channels=decoder_base_channels,
            growth_rate=decoder_growth_rate,
            num_dense_layers=decoder_num_dense_layers,
            use_edge_head=use_edge_head,
            use_local_fusion=use_local_detail,
            local_channels=local_channels,
            local_fusion_stage=local_fusion_stage,
        )

    def forward(self, image, return_prior=False, return_edge=False):
        """Predict infrared small-target mask logits.

        Args:
            image: RGB input tensor shaped [B, 3, H, W].
            return_prior: if True, also expose the high-resolution prior map.
            return_edge: if True, return decoder auxiliary edge logits.

        Returns:
            mask logits [B, 1, H, W], or a dict with mask/edge logits when
            return_edge=True. The prior map is attached when return_prior=True.
        """
        if image.ndim != 4:
            raise ValueError(f"Expected image shape [B, 3, H, W], got {tuple(image.shape)}")
        if image.shape[1] != 3:
            raise ValueError(f"Expected 3 input image channels, got {image.shape[1]}")

        output_size = image.shape[-2:]
        foundation_feature = self.encoder(image)
        prior_map = None
        if self.use_ipgfa:
            adapted_feature, prior_map = self.ipgfa(image, foundation_feature)
        else:
            adapted_feature = foundation_feature
        local_feature = self.local_branch(image) if self.use_local_detail else None

        decoder_output = self.decoder(
            adapted_feature,
            output_size=output_size,
            return_edge=return_edge,
            local_feature=local_feature,
        )

        if return_edge:
            if return_prior and prior_map is not None:
                decoder_output["prior_map"] = prior_map
            return decoder_output

        if return_prior:
            return decoder_output, prior_map
        return decoder_output
