"""Shared utility modules for AetherLoop."""

from src.utils.config import apply_overrides, deep_merge, load_config, load_yaml, save_config
from src.utils.logger import (
    ExperimentLogger,
    format_eta,
    get_peak_vram_mb,
    read_metrics_jsonl,
)
from src.utils.numerics import (
    GradHealth,
    NonFiniteError,
    NonFiniteGuard,
    assert_finite,
    check_gradients_finite,
    clip_and_check_gradients,
    compute_grad_norm,
)
from src.utils.plotter import MetricsPlotter, compute_ema
from src.utils.run_dir import RunPaths, create_run_dir
from src.utils.seed import amp_autocast, resolve_amp_dtype, resolve_device, set_global_seed
from src.utils.vocoder import (
    EnCodecLatentCodec,
    HiFiGANVocoder,
    mel_m11_to_waveform,
    save_waveform_wav,
)
from src.utils.visualizer import (
    save_benchmark_comparison_plot,
    save_flops_matched_benchmark_plot,
    save_ocr_benchmark_comparison_plot,
    save_ocr_unmasking_strip,
    save_rgb_generation_panel,
    save_spectrogram_generation_panel,
    save_warp_progression_strip,
)

__all__ = [
    "EnCodecLatentCodec",
    "ExperimentLogger",
    "GradHealth",
    "HiFiGANVocoder",
    "MetricsPlotter",
    "NonFiniteError",
    "NonFiniteGuard",
    "RunPaths",
    "amp_autocast",
    "apply_overrides",
    "assert_finite",
    "check_gradients_finite",
    "clip_and_check_gradients",
    "compute_ema",
    "compute_grad_norm",
    "create_run_dir",
    "deep_merge",
    "format_eta",
    "get_peak_vram_mb",
    "load_config",
    "load_yaml",
    "mel_m11_to_waveform",
    "read_metrics_jsonl",
    "resolve_amp_dtype",
    "resolve_device",
    "save_benchmark_comparison_plot",
    "save_config",
    "save_flops_matched_benchmark_plot",
    "save_ocr_benchmark_comparison_plot",
    "save_ocr_unmasking_strip",
    "save_rgb_generation_panel",
    "save_spectrogram_generation_panel",
    "save_warp_progression_strip",
    "save_waveform_wav",
    "set_global_seed",
]
