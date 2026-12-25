"""Unit tests for Milestone 1.3: synthetic warped geometric dataset with exact GT flows."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from src.data import (
    RealImageWarpDataset,
    SyntheticWarpDataset,
    compute_warp_epe,
    compute_warped_mask_iou,
)
from src.models import VisionIGSL, warp_image
from src.utils import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE1_CONFIG = REPO_ROOT / "configs" / "phase1_vision_igsl.yaml"


@pytest.mark.parametrize("warp_type", ["homography", "tps", "both"])
def test_synthetic_warp_dataset_shapes_and_roundtrip_accuracy(warp_type: str) -> None:
    """Ground-truth unwarping flow accurately recovers clean_image and achieves high mask IoU."""
    ds = SyntheticWarpDataset(
        num_samples=8,
        image_size=64,
        in_channels=3,
        warp_type=warp_type,  # type: ignore[arg-type]
        max_displacement=0.20,
        noise_std=0.0,
        seed=42,
    )
    sample = ds[0]

    assert sample["warped_image"].shape == (3, 64, 64)
    assert sample["clean_image"].shape == (3, 64, 64)
    assert sample["gt_flow"].shape == (2, 64, 64)
    assert sample["clean_mask"].shape == (1, 64, 64)
    assert sample["warped_mask"].shape == (1, 64, 64)

    for key, tensor in sample.items():
        assert torch.isfinite(tensor).all(), f"Non-finite values in {key}"

    assert 0.0 <= sample["warped_image"].min().item()
    assert sample["warped_image"].max().item() <= 1.0

    # Round-trip check: unwarping warped_image with gt_flow recovers clean_image in the interior.
    recovered = warp_image(
        sample["warped_image"].unsqueeze(0),
        sample["gt_flow"].unsqueeze(0),
    )
    # Inspect central 60% interior to avoid out-of-frame border clamping effects.
    margin = 12
    interior_l1 = (
        recovered[:, :, margin:-margin, margin:-margin]
        - sample["clean_image"].unsqueeze(0)[:, :, margin:-margin, margin:-margin]
    ).abs().mean().item()
    assert interior_l1 < 0.06

    # GT flow achieves near-perfect mask IoU and zero EPE against itself.
    gt_epe = compute_warp_epe(sample["gt_flow"].unsqueeze(0), sample["gt_flow"].unsqueeze(0))
    assert gt_epe.item() < 1e-3

    gt_iou = compute_warped_mask_iou(
        sample["warped_mask"].unsqueeze(0),
        sample["gt_flow"].unsqueeze(0),
        sample["clean_mask"].unsqueeze(0),
    )
    assert gt_iou.item() > 0.85


def test_synthetic_warp_dataset_determinism_and_split_separation() -> None:
    """Identical index+seed is bit-deterministic; train and val splits differ."""
    cfg = load_config(PHASE1_CONFIG, overrides=["dataset.train_samples=16", "dataset.val_samples=8"])
    train_ds_a = SyntheticWarpDataset.from_config(cfg, split="train")
    train_ds_b = SyntheticWarpDataset.from_config(cfg, split="train")
    val_ds = SyntheticWarpDataset.from_config(cfg, split="val")

    assert len(train_ds_a) == 16
    assert len(val_ds) == 8

    item_a = train_ds_a[3]
    item_b = train_ds_b[3]
    item_val = val_ds[3]
    assert torch.equal(item_a["warped_image"], item_b["warped_image"])
    assert torch.equal(item_a["gt_flow"], item_b["gt_flow"])
    assert not torch.equal(item_a["gt_flow"], item_val["gt_flow"])


def test_dataloader_integration_with_vision_igsl() -> None:
    """SyntheticWarpDataset batches cleanly through DataLoader into VisionIGSL."""
    ds = SyntheticWarpDataset(num_samples=8, image_size=32, in_channels=3, seed=9)
    loader = DataLoader(ds, batch_size=4, shuffle=False)
    batch = next(iter(loader))

    model = VisionIGSL(in_channels=3, hidden_channels=16, default_num_loops=2, num_groups=4)
    out = model(batch["warped_image"], return_all_outputs=True)

    epe = compute_warp_epe(out.final_flow, batch["gt_flow"])
    iou = compute_warped_mask_iou(batch["warped_mask"], out.final_flow, batch["clean_mask"])
    assert torch.isfinite(epe)
    assert 0.0 <= iou.item() <= 1.0


def test_real_image_warp_dataset_wrapper() -> None:
    """RealImageWarpDataset embeds images in canonical viewport with exact GT unwarping flow."""
    mock_images = [(torch.rand(3, 32, 32), i % 10) for i in range(6)]
    ds = RealImageWarpDataset(
        dataset_name="cifar10",
        max_samples=6,
        image_size=48,
        in_channels=3,
        warp_type="homography",
        max_displacement=0.20,
        noise_std=0.0,
        seed=12,
        base_dataset=mock_images,  # type: ignore[arg-type]
    )
    assert len(ds) == 6
    sample = ds[0]
    assert sample["warped_image"].shape == (3, 48, 48)
    assert sample["clean_image"].shape == (3, 48, 48)
    assert sample["gt_flow"].shape == (2, 48, 48)

    gt_iou = compute_warped_mask_iou(
        sample["warped_mask"].unsqueeze(0),
        sample["gt_flow"].unsqueeze(0),
        sample["clean_mask"].unsqueeze(0),
    )
    assert gt_iou.item() > 0.90
