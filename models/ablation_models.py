import torch
import torch.nn as nn
import torch.nn.functional as F

from models.dinov2_encoder import DINOv2Encoder
from models.dnanet_decoder import ConvBNReLU, DNANetDecoder, DenseConvBlock, MultiScaleContextBlock
from models.ipgfa import IPGFA
from models.ippf_net import IPPFNet
from models.local_detail_branch import LocalDetailBranch
from models.local_contrast_prior import LocalContrastPrior
from models.prior_guided_fusion import PriorGuidedFusion


class DNANetBaseline(nn.Module):
    """CNN-only DNANet-style baseline without DINOv2 or infrared prior."""

    def __init__(self, feature_channels=128):
        super().__init__()

        self.encoder = nn.Sequential(
            ConvBNReLU(3, 64),
            ConvBNReLU(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            ConvBNReLU(64, feature_channels),
            ConvBNReLU(feature_channels, feature_channels),
            nn.MaxPool2d(kernel_size=2, stride=2),
            ConvBNReLU(feature_channels, feature_channels),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.context = MultiScaleContextBlock(feature_channels, feature_channels)
        self.dense = DenseConvBlock(feature_channels, growth_rate=64, num_layers=3)
        self.projection = ConvBNReLU(self.dense.out_channels, feature_channels, kernel_size=1)
        self.decoder = DNANetDecoder(in_channels=feature_channels, base_channels=128)

    def forward(self, image):
        output_size = image.shape[-2:]
        feature = self.encoder(image)
        context = self.context(feature)
        dense = self.dense(context)
        feature = self.projection(dense) + feature
        return self.decoder(feature, output_size=output_size)


class DINOv2DNANetModel(nn.Module):
    """DINOv2 encoder with DNANet-style decoder, no infrared prior."""

    def __init__(self):
        super().__init__()
        self.encoder = DINOv2Encoder()
        self.decoder = DNANetDecoder()

    def forward(self, image):
        output_size = image.shape[-2:]
        feature = self.encoder(image)
        return self.decoder(feature, output_size=output_size)


class DINOv2LCPDNANetModel(nn.Module):
    """DINOv2 + Local Contrast Prior + DNANet decoder without learnable attention."""

    def __init__(self):
        super().__init__()
        self.encoder = DINOv2Encoder()
        self.prior = LocalContrastPrior()
        self.decoder = DNANetDecoder()

    def forward(self, image, return_prior=False):
        output_size = image.shape[-2:]
        feature = self.encoder(image)
        gray_image = self._rgb_to_gray(image)
        prior_map = self.prior(gray_image)
        prior_feature = F.interpolate(
            prior_map,
            size=feature.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        fused_feature = feature * (1.0 + prior_feature)
        pred_mask = self.decoder(fused_feature, output_size=output_size)

        if return_prior:
            return pred_mask, prior_map
        return pred_mask

    @staticmethod
    def _rgb_to_gray(image):
        weights = image.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        return torch.sum(image * weights, dim=1, keepdim=True)


class PriorGuidedAttentionModel(nn.Module):
    """DINOv2 + Local Contrast Prior + Prior-Guided Attention + DNANet decoder."""

    def __init__(self):
        super().__init__()
        self.encoder = DINOv2Encoder()
        self.prior = LocalContrastPrior()
        self.fusion = PriorGuidedFusion()
        self.decoder = DNANetDecoder()

    def forward(self, image, return_prior=False):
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


class OptimizedPriorGuidedAttentionModel(nn.Module):
    """DINOv2 + multi-scale LCP + bidirectional prior gate + DNANet decoder."""

    def __init__(self):
        super().__init__()
        self.encoder = DINOv2Encoder()
        self.prior = LocalContrastPrior(
            kernel_size=(3, 5, 7, 11),
            normalize_mode="robust",
            learnable_weights=True,
        )
        self.fusion = PriorGuidedFusion(bidirectional=True)
        self.decoder = DNANetDecoder()

    def forward(self, image, return_prior=False):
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


class EdgeAuxOptimizedPriorGuidedAttentionModel(nn.Module):
    """Optimized prior-guided model with an auxiliary edge prediction head."""

    supports_edge_aux = True

    def __init__(self):
        super().__init__()
        self.encoder = DINOv2Encoder()
        self.prior = LocalContrastPrior(
            kernel_size=(3, 5, 7, 11),
            normalize_mode="robust",
            learnable_weights=True,
        )
        self.fusion = PriorGuidedFusion(bidirectional=True)
        self.decoder = DNANetDecoder(use_edge_head=True)

    def forward(self, image, return_prior=False, return_edge=False):
        output_size = image.shape[-2:]
        feature = self.encoder(image)
        gray_image = self._rgb_to_gray(image)
        prior_map = self.prior(gray_image)
        fused_feature = self.fusion(feature, prior_map)
        decoder_output = self.decoder(
            fused_feature,
            output_size=output_size,
            return_edge=return_edge,
        )

        if return_edge:
            if return_prior:
                decoder_output["prior_map"] = prior_map
            return decoder_output

        if return_prior:
            return decoder_output, prior_map
        return decoder_output

    @staticmethod
    def _rgb_to_gray(image):
        weights = image.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        return torch.sum(image * weights, dim=1, keepdim=True)


class EdgeAuxLocalDetailPriorGuidedAttentionModel(nn.Module):
    """Optimized prior-guided model with local detail fusion and edge auxiliary head."""

    supports_edge_aux = True

    def __init__(self):
        super().__init__()
        self.encoder = DINOv2Encoder()
        self.prior = LocalContrastPrior(
            kernel_size=(3, 5, 7, 11),
            normalize_mode="robust",
            learnable_weights=True,
        )
        self.fusion = PriorGuidedFusion(bidirectional=True)
        self.local_branch = LocalDetailBranch(out_channels=128)
        self.decoder = DNANetDecoder(
            use_edge_head=True,
            use_local_fusion=True,
            local_channels=128,
            local_fusion_stage=1,
        )

    def forward(self, image, return_prior=False, return_edge=False):
        output_size = image.shape[-2:]
        feature = self.encoder(image)
        local_feature = self.local_branch(image)
        gray_image = self._rgb_to_gray(image)
        prior_map = self.prior(gray_image)
        fused_feature = self.fusion(feature, prior_map)
        decoder_output = self.decoder(
            fused_feature,
            output_size=output_size,
            return_edge=return_edge,
            local_feature=local_feature,
        )

        if return_edge:
            if return_prior:
                decoder_output["prior_map"] = prior_map
            return decoder_output

        if return_prior:
            return decoder_output, prior_map
        return decoder_output

    @staticmethod
    def _rgb_to_gray(image):
        weights = image.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        return torch.sum(image * weights, dim=1, keepdim=True)


MODEL_ALIASES = {
    "dnanet": DNANetBaseline,
    "dnanet_baseline": DNANetBaseline,
    "dinov2_dnanet": DINOv2DNANetModel,
    "dinov2_lcp_dnanet": DINOv2LCPDNANetModel,
    "prior_guided": PriorGuidedAttentionModel,
    "dinov2_lcp_attention_dnanet": PriorGuidedAttentionModel,
    "prior_guided_optimized": OptimizedPriorGuidedAttentionModel,
    "dinov2_multiscale_lcp_bidir_dnanet": OptimizedPriorGuidedAttentionModel,
    "prior_guided_optimized_edge": EdgeAuxOptimizedPriorGuidedAttentionModel,
    "dinov2_multiscale_lcp_bidir_edge_dnanet": EdgeAuxOptimizedPriorGuidedAttentionModel,
    "prior_guided_optimized_edge_local": EdgeAuxLocalDetailPriorGuidedAttentionModel,
    "dinov2_multiscale_lcp_bidir_edge_local_dnanet": EdgeAuxLocalDetailPriorGuidedAttentionModel,
    "ippf_net": IPPFNet,
    "ipgfa_dinov2_edge_local": IPPFNet,
}


def build_model(model_name, config=None):
    if model_name not in MODEL_ALIASES:
        valid_names = ", ".join(sorted(MODEL_ALIASES))
        raise ValueError(f"Unknown model name: {model_name}. Valid names: {valid_names}")
    if model_name in {"ippf_net", "ipgfa_dinov2_edge_local"}:
        return build_ippf_net(config)
    return MODEL_ALIASES[model_name]()


def build_ippf_net(config=None):
    model_config = _section(config, "model")
    ipg_config = _section(config, "ipg")
    pga_config = _section(config, "pga")
    local_config = _section(config, "local_detail")
    pyramid_config = _section(config, "feature_pyramid")
    decoder_config = _section(config, "decoder")
    edge_config = _section(config, "edge_aux")

    feature_channels = int(_value(model_config, "feature_channels", 384))
    local_channels = int(_value(local_config, "channels", 128))
    local_pyramid_channels = int(_value(local_config, "pyramid_channels", 192))
    use_multilevel_dino = bool(_value(pyramid_config, "multilevel_dino", False))
    use_hybrid_fpn = bool(_value(pyramid_config, "hybrid_fpn", False))
    dino_out_indices = _int_sequence(
        _value(pyramid_config, "dino_out_indices", (2, 5, 8, 11))
    )
    if use_multilevel_dino and len(dino_out_indices) != 4:
        raise ValueError(
            "IPPF-Net multi-level DINO fusion currently requires exactly "
            f"four output indices, got {dino_out_indices}."
        )
    freeze_backbone = bool(_value(model_config, "freeze_backbone", True))
    trainable_blocks = (
        0
        if freeze_backbone
        else int(_value(model_config, "trainable_blocks", 2))
    )
    encoder = DINOv2Encoder(
        model_name=_value(model_config, "backbone", "dinov2_vits14"),
        trainable_blocks=trainable_blocks,
        out_indices=dino_out_indices if use_multilevel_dino else None,
    )
    use_ipgfa = bool(
        _first_not_none(
            _value(ipg_config, "enabled", None),
            _value(model_config, "use_prior", None),
            True,
        )
    )
    use_pga = bool(_value(pga_config, "enabled", True))
    use_local_detail = bool(_value(local_config, "enabled", True))
    local_prior_guidance = bool(_value(local_config, "prior_guidance", False))
    use_edge_head = bool(
        _first_not_none(
            _value(decoder_config, "use_edge_head", None),
            _value(edge_config, "enabled", None),
            True,
        )
    )

    ipgfa = None
    if use_ipgfa:
        adapter_mode = _value(pga_config, "mode", "bidirectional_residual")
        if not use_pga:
            adapter_mode = "none"
        ipgfa = IPGFA(
            feature_channels=feature_channels,
            prior_kernel_size=_kernel_sizes(_value(ipg_config, "kernel_size", (3, 5, 7, 11))),
            prior_normalize_mode=_value(ipg_config, "normalize_mode", "robust"),
            prior_learnable_weights=bool(_value(ipg_config, "learnable_weights", True)),
            prior_contrast_mode=_value(ipg_config, "contrast_mode", "abs"),
            prior_hidden_channels=int(_value(pga_config, "hidden_channels", 32)),
            adapter_mode=adapter_mode,
            bidirectional=_value(pga_config, "bidirectional", None),
            initial_modulation=float(_value(pga_config, "initial_modulation", 0.5)),
        )

    return IPPFNet(
        encoder=encoder,
        ipgfa=ipgfa,
        feature_channels=feature_channels,
        local_channels=local_channels,
        use_ipgfa=use_ipgfa,
        use_local_detail=use_local_detail,
        local_prior_guidance=local_prior_guidance,
        local_prior_gain=float(_value(local_config, "prior_gain", 0.2)),
        use_edge_head=use_edge_head,
        local_fusion_stage=int(_value(local_config, "fusion_stage", 1)),
        decoder_base_channels=int(_value(decoder_config, "base_channels", 128)),
        decoder_growth_rate=int(_value(decoder_config, "growth_rate", 64)),
        decoder_num_dense_layers=int(_value(decoder_config, "num_dense_layers", 3)),
        use_multilevel_dino=use_multilevel_dino,
        use_hybrid_fpn=use_hybrid_fpn,
        fpn_channels=int(_value(pyramid_config, "fpn_channels", 128)),
        local_pyramid_channels=local_pyramid_channels,
    )


def _section(config, key):
    if config is None or key not in config:
        return {}
    return config[key]


def _value(config, key, default=None):
    if config is None or key not in config:
        return default
    return config[key]


def _first_not_none(*values):
    for value in values:
        if value is not None:
            return value
    return None


def _kernel_sizes(value):
    if isinstance(value, int):
        return (value,)
    if isinstance(value, str):
        parts = [part.strip() for part in value.replace(";", ",").split(",")]
        return tuple(int(part) for part in parts if part)
    return tuple(int(item) for item in value)


def _int_sequence(value):
    if isinstance(value, int):
        return (value,)
    if isinstance(value, str):
        stripped = value.strip().strip("[]()")
        parts = [part.strip() for part in stripped.replace(";", ",").split(",")]
        return tuple(int(part) for part in parts if part)
    return tuple(int(item) for item in value)


def freeze_backbone_if_needed(model, freeze_backbone=True, trainable_blocks=2):
    if not hasattr(model, "encoder"):
        return
    if isinstance(model.encoder, DINOv2Encoder):
        model.encoder.set_trainable_blocks(
            0 if freeze_backbone else trainable_blocks
        )


def get_trainable_parameters(model):
    return [param for param in model.parameters() if param.requires_grad]
