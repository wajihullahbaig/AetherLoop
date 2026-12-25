"""Dataset loaders and procedural synthetic data generators for AetherLoop."""

from src.data.audio_dataset import (
    SYNTHETIC_AUDIO_CLASSES,
    ESC50SpectrogramDataset,
    SyntheticAudioSpectrogramDataset,
    denormalize_log_mel,
    normalize_log_mel,
)
from src.data.image_gen_dataset import (
    RGBImageGenDataset,
    compute_batch_ssim,
    compute_color_channel_stats,
    compute_feature_frechet_distance,
    denormalize_rgb,
    normalize_rgb,
)
from src.data.ocr_dataset import (
    DEFAULT_CHARSET,
    EMNISTWordDataset,
    OCRTokenizer,
    SyntheticOCRDataset,
    compute_cer,
    compute_wer,
)
from src.data.real_warps import RealImageWarpDataset
from src.data.text_dataset import CharTextDataset, CharTokenizer
from src.data.synthetic_warps import (
    SyntheticWarpDataset,
    compute_warp_epe,
    compute_warped_mask_iou,
    generate_geometric_scene,
    sample_homography_flows,
    sample_tps_flows,
)

__all__ = [
    "CharTextDataset",
    "CharTokenizer",
    "DEFAULT_CHARSET",
    "EMNISTWordDataset",
    "ESC50SpectrogramDataset",
    "OCRTokenizer",
    "RGBImageGenDataset",
    "RealImageWarpDataset",
    "SYNTHETIC_AUDIO_CLASSES",
    "SyntheticAudioSpectrogramDataset",
    "SyntheticOCRDataset",
    "SyntheticWarpDataset",
    "compute_batch_ssim",
    "compute_cer",
    "compute_color_channel_stats",
    "compute_feature_frechet_distance",
    "compute_warp_epe",
    "compute_warped_mask_iou",
    "compute_wer",
    "denormalize_log_mel",
    "denormalize_rgb",
    "generate_geometric_scene",
    "normalize_log_mel",
    "normalize_rgb",
    "sample_homography_flows",
    "sample_tps_flows",
]
