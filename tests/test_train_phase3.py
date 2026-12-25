"""End-to-end smoke test for Milestone 3.3 & 3.4: ImageLoop-DiT training, RGB strips, and FLOPs benchmark."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from scripts.train_image_gen import train_image_loop_dit
from src.data import RGBImageGenDataset
from src.utils import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE3_CONFIG = REPO_ROOT / "configs" / "phase3_image_loop_dit.yaml"


def test_phase3_image_loop_dit_training_and_flops_benchmark_smoke(tmp_path: Path) -> None:
    """Offline 1-epoch smoke run produces logs, checkpoints, RGB sample panel, and FLOPs chart."""
    cfg = load_config(
        PHASE3_CONFIG,
        overrides=[
            f"experiment.output_root={tmp_path.as_posix()}",
            "experiment.run_name=dit_smoke",
            "compute.device=cpu",
            "compute.precision=float32",
            "model.d_model=64",
            "model.n_heads=4",
            "model.ffn_mult=2",
            "model.num_loops=2",
            "dataset.batch_size=8",
            "training.epochs=1",
            "training.num_inference_steps=4",
            "training.save_samples_every_n_epochs=1",
            "training.num_visual_samples=4",
            "logging.log_every_n_steps=1",
            "logging.plot_every_n_steps=2",
            "logging.plot_dpi=100",
        ],
    )

    mock_train = RGBImageGenDataset(
        source="cifar10",
        split="train",
        image_size=32,
        max_samples=16,
        horizontal_flip=False,
        base_dataset=[(torch.rand(3, 32, 32), i % 10) for i in range(16)],  # type: ignore[arg-type]
    )
    mock_val = RGBImageGenDataset(
        source="cifar10",
        split="val",
        image_size=32,
        max_samples=16,
        horizontal_flip=False,
        base_dataset=[(torch.rand(3, 32, 32), i % 10) for i in range(16)],  # type: ignore[arg-type]
    )

    summary = train_image_loop_dit(
        cfg,
        run_flops_benchmark=True,
        train_dataset_override=mock_train,
        val_dataset_override=mock_val,
    )
    run_dir = Path(summary["run_dir"])

    for rel in (
        "config.yaml",
        "train.log",
        "metrics.csv",
        "metrics.jsonl",
        "checkpoints/best.pt",
        "checkpoints/last.pt",
        "plots/loss_curves.jpg",
        "plots/per_loop_loss.jpg",
        "plots/metrics_overview.jpg",
        "plots/samples/epoch_001.jpg",
        "plots/flops_matched_benchmark.jpg",
    ):
        p = run_dir / rel
        assert p.is_file(), f"Missing artifact: {p}"
        if p.suffix == ".jpg":
            with Image.open(p) as img:
                assert img.format == "JPEG"

    assert set(summary["flops_summary"].keys()) == {"S=40, T=1", "S=20, T=2", "S=10, T=4"}
