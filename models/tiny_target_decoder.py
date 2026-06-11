from models.dnanet_decoder import DNANetDecoder


class TinyTargetDecoder(DNANetDecoder):
    """Detail-aware tiny-target decoder.

    This class gives the main IPPF-Net decoder a task-oriented name while
    reusing the existing DNANet-style implementation:

        - multi-scale context aggregation
        - dense feature reuse
        - progressive upsampling refinement
        - optional local detail fusion
        - optional edge auxiliary prediction

    Keeping this as a thin subclass preserves the existing decoder behavior and
    state-dict layout under IPPFNet.decoder.
    """

    pass
