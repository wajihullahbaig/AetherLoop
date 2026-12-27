"""Modality-specific AetherLoop model assemblies."""

from src.models.audio_loop_dit import AudioLoopDiT, AudioLoopDiTOutput
from src.models.image_loop_dit import (
    ImageLoopDiT,
    ImageLoopDiTOutput,
    compute_flow_matching_targets,
)
from src.models.iterative_unet_fm import IterativeUNetFM, IterativeUNetFMOutput
from src.models.looped_convnext_fm import (
    LoopedConvNeXt1DFM,
    LoopedConvNeXt1DFMOutput,
    LoopedConvNeXtFM,
    LoopedConvNeXtFMOutput,
)
from src.models.looped_seq2seq import (
    LoopedSeq2SeqOutput,
    LoopedT5Seq2Seq,
    ModalityPrefixProjector,
)
from src.models.looped_unet_fm import (
    LoopedUNetFM,
    LoopedUNetFMOutput,
    TimeGatedMultiScalePrior,
)
from src.models.ocr_dual_loop import (
    AutoregressiveOCRBaseline,
    CrossAttnTransformerCore,
    DualOCRDecodeResult,
    DualOCRForwardOutput,
    DualSpaceLoopedOCR,
    VisualSequenceEncoder,
    apply_random_token_mask,
)
from src.models.unified_aetherloop import (
    TASK_TO_ID,
    UnifiedAetherLoop,
    UnifiedLoopedCore,
    UnifiedTaskOutput,
)
from src.models.vision_igsl import (
    IGSLOutput,
    MultiScaleConvCore,
    VisionIGSL,
    WarpHead,
    make_identity_grid,
    warp_image,
)

__all__ = [
    "AudioLoopDiT",
    "AudioLoopDiTOutput",
    "AutoregressiveOCRBaseline",
    "CrossAttnTransformerCore",
    "DualOCRDecodeResult",
    "DualOCRForwardOutput",
    "DualSpaceLoopedOCR",
    "IGSLOutput",
    "ImageLoopDiT",
    "ImageLoopDiTOutput",
    "IterativeUNetFM",
    "IterativeUNetFMOutput",
    "LoopedConvNeXt1DFM",
    "LoopedConvNeXt1DFMOutput",
    "LoopedConvNeXtFM",
    "LoopedConvNeXtFMOutput",
    "LoopedSeq2SeqOutput",
    "LoopedT5Seq2Seq",
    "LoopedUNetFM",
    "ModalityPrefixProjector",
    "LoopedUNetFMOutput",
    "MultiScaleConvCore",
    "TASK_TO_ID",
    "TimeGatedMultiScalePrior",
    "UnifiedAetherLoop",
    "UnifiedLoopedCore",
    "UnifiedTaskOutput",
    "VisionIGSL",
    "VisualSequenceEncoder",
    "WarpHead",
    "apply_random_token_mask",
    "compute_flow_matching_targets",
    "make_identity_grid",
    "warp_image",
]
