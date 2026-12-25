"""Unit tests for Milestone 3.1: RGB image generation pipeline and color/SSIM/FID metrics."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from src.data import (
    RGBImageGenDataset,
    compute_batch_ssim,
    compute_color_channel_stats,
    compute_feature_frechet_distance,
    denormalize_rgb,
    normalize_rgb,
)
from src.utils import load_config, set_global_seed

REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE3_CONFIG = REPO_ROOT / "configs" / "phase3_image_loop_dit.yaml"


def test_rgb_dataset_normalization_and_optional_priors() -> None:
    """RGBImageGenDataset returns [-1, 1] RGB images, class labels, and optional classical priors."""
    set_global_seed(7)
    mock_imgs = [(torch.rand(3, 32, 32), i % 10) for i in range(8)]
    ds = RGBImageGenDataset(
        source="cifar10",
        split="train",
        image_size=32,
        max_samples=8,
        horizontal_flip=False,
        return_priors=True,
        num_pyramid_levels=3,
        use_sobel=True,
        use_hessian=False,
        pyramid_on_luminance=False,
        base_dataset=mock_imgs,  # type: ignore[arg-type]
    )
    assert len(ds) == 8
    assert ds.prior_channels == 3 + 3 * 3  # Sobel(3) + RGB Laplacian(9)

    sample = ds[0]
    assert sample["image"].shape == (3, 32, 32)
    assert sample["image"].min().item() >= -1.0 - 1e-5
    assert sample["image"].max().item() <= 1.0 + 1e-5
    assert sample["priors"].shape == (12, 32, 32)
    assert torch.isfinite(sample["priors"]).all()

    restored = denormalize_rgb(sample["image"])
    assert torch.allclose(normalize_rgb(restored), sample["image"], atol=1e-5)


def test_real_downloaded_cifar10_pipeline_if_present() -> None:
    """When data/image_gen/cifar10 is present, RGBImageGenDataset loads real batches from YAML."""
    cifar_dir = REPO_ROOT / "data" / "image_gen" / "cifar10"
    if not cifar_dir.exists():
        pytest.skip("CIFAR-10 not downloaded locally; verified offline path.")

    cfg = load_config(
        PHASE3_CONFIG,
        overrides=["dataset.train_samples=16", "dataset.val_samples=8", "dataset.batch_size=4"],
    )
    ds = RGBImageGenDataset.from_config(cfg, split="train")
    batch = next(iter(DataLoader(ds, batch_size=4, shuffle=False)))
    assert batch["image"].shape == (4, 3, 32, 32)
    assert batch["label"].shape == (4,)
    assert batch["image"].min().item() >= -1.0 - 1e-5
    assert batch["image"].max().item() <= 1.0 + 1e-5


def test_color_stats_ssim_and_frechet_distance() -> None:
    """Color stats, SSIM, and Frechet Distance behave accurately on identical vs shifted batches."""
    set_global_seed(42)
    a = torch.rand(8, 3, 32, 32)
    noisy = (a + 0.15 * torch.randn_like(a)).clamp(0.0, 1.0)

    assert compute_batch_ssim(a, a).item() == pytest.approx(1.0, abs=1e-4)
    assert compute_batch_ssim(a, noisy).item() < 0.95

    same_stats = compute_color_channel_stats(a, a)
    assert same_stats["color_mean_l1"] == pytest.approx(0.0, abs=1e-6)
    assert same_stats["color_std_l1"] == pytest.approx(0.0, abs=1e-6)

    feats_a = torch.randn(64, 16)
    feats_b = feats_a + 1.5
    assert compute_feature_frechet_distance(feats_a, feats_a) == pytest.approx(0.0, abs=1e-4)
    assert compute_feature_frechet_distance(feats_a, feats_b) > 10.0
