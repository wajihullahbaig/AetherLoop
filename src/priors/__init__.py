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
from src.priors.vision_priors import (
    GaussianLaplacianPyramid,
    HessianFilter,
    PyramidOutput,
    SobelFilter,
    VisionPriorExtractor,
)

__all__ = [
    "AudioPriorExtractor",
    "GaussianLaplacianPyramid",
    "HPSSPrior",
    "HessianFilter",
    "MelFilterbank",
    "PyramidOutput",
    "STFTOutput",
    "STFTTransform",
    "SobelFilter",
    "VisionPriorExtractor",
    "compute_log_mel_l1",
    "compute_spectral_convergence",
]
