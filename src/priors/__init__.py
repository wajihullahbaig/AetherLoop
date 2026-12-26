"""Classical signal-processing priors (fixed/frozen anchors) for AetherLoop."""

from src.priors.audio_priors import (
    AudioPriorExtractor,
    HPSSPrior,
    MelFilterbank,
    STFTOutput,
    STFTTransform,
    compute_log_mel_l1,
    compute_spectral_convergence,
)
from src.priors.repa_teacher import (
    FrozenDINOv2Teacher,
    REPAProjectionLoss,
    compute_dinov2_fid,
)
from src.priors.vision_priors import (
    GaussianLaplacianPyramid,
    HessianFilter,
    PyramidOutput,
    SobelFilter,
    VisionPriorExtractor,
)

__all__ = [
    "AudioPriorExtractor",
    "FrozenDINOv2Teacher",
    "GaussianLaplacianPyramid",
    "HPSSPrior",
    "HessianFilter",
    "MelFilterbank",
    "PyramidOutput",
    "REPAProjectionLoss",
    "STFTOutput",
    "STFTTransform",
    "SobelFilter",
    "VisionPriorExtractor",
    "compute_dinov2_fid",
    "compute_log_mel_l1",
    "compute_spectral_convergence",
]
