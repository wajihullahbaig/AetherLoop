"""End-to-end smoke tests for Milestone 1.4 & 1.5: Phase 1 training, checkpoints, and JPG strips."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from scripts.train import train_phase1_vision
from src.utils import load_config, save_benchmark_comparison_plot

REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE1_CONFIG = REPO_ROOT / "configs" / "phase1_vision_igsl.yaml"


def test_phase1_training_smoke_generates_all_artifacts(tmp_path: Path) -> None:
    """A minimal 2-epoch run produces logs, CSV/JSONL, checkpoints, curves, and per-loop JPG strips."""
    cfg = load_config(
        PHASE1_CONFIG,
        overrides=[
            f"experiment.output_root={tmp_path.as_posix()}",
            "experiment.run_name=smoke_t2",
            "compute.device=cpu",
            "compute.precision=float32",
            "model.hidden_channels=16",
            "model.num_groups=4",
            "model.num_loops=2",
            "dataset.image_size=32",
            "dataset.train_samples=16",
            "dataset.val_samples=8",
            "dataset.batch_size=8",
            "training.epochs=2",
            "training.save_samples_every_n_epochs=1",
            "training.num_visual_samples=2",
            "logging.log_every_n_steps=1",
            "logging.plot_every_n_steps=2",
            "logging.plot_dpi=100",
        ],
    )

    summary = train_phase1_vision(cfg)
    run_dir = Path(summary["run_dir"])

    assert (run_dir / "config.yaml").is_file()
    assert (run_dir / "train.log").is_file()
    assert (run_dir / "metrics.csv").is_file()
    assert (run_dir / "metrics.jsonl").is_file()
    assert (run_dir / "checkpoints" / "best.pt").is_file()
    assert (run_dir / "checkpoints" / "last.pt").is_file()

    expected_jpgs = [
        run_dir / "plots" / "loss_curves.jpg",
        run_dir / "plots" / "per_loop_loss.jpg",
        run_dir / "plots" / "metrics_overview.jpg",
        run_dir / "plots" / "samples" / "epoch_001.jpg",
        run_dir / "plots" / "samples" / "epoch_002.jpg",
    ]
    for jpg_path in expected_jpgs:
        assert jpg_path.is_file(), f"Missing expected JPG: {jpg_path}"
        assert jpg_path.stat().st_size > 1000
        with Image.open(jpg_path) as img:
            assert img.format == "JPEG"

    # Also verify benchmark comparison plot generation.
    comp_path = save_benchmark_comparison_plot(
        {
            "T=1": {"val_epe": 0.12, "val_iou": 0.72, "peak_vram_mb": 420.0, "latency_ms": 4.2},
            "T=4": {"val_epe": 0.05, "val_iou": 0.89, "peak_vram_mb": 680.0, "latency_ms": 11.5},
        },
        output_path=tmp_path / "comparison.jpg",
        dpi=100,
    )
    assert comp_path.is_file()
    with Image.open(comp_path) as img:
        assert img.format == "JPEG"
