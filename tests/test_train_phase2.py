"""End-to-end smoke tests for Milestone 2.3 & 2.4: Dual-Space OCR training, AR baseline, and JPG strips."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from scripts.train_ocr import train_autoregressive_baseline, train_dual_ocr
from src.utils import load_config, save_ocr_benchmark_comparison_plot

REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE2_CONFIG = REPO_ROOT / "configs" / "phase2_ocr_dual.yaml"


def test_phase2_dual_and_ar_training_smoke(tmp_path: Path) -> None:
    """Both DualSpaceLoopedOCR and AutoregressiveOCRBaseline produce logs, checkpoints, and JPGs."""
    base_overrides = [
        f"experiment.output_root={tmp_path.as_posix()}",
        "compute.device=cpu",
        "compute.precision=float32",
        "model.vision_hidden_channels=16",
        "model.vision_num_groups=4",
        "model.vision_num_loops=2",
        "model.d_model=64",
        "model.n_heads=4",
        "model.ffn_mult=2",
        "model.text_num_loops=2",
        "dataset.train_samples=8",
        "dataset.val_samples=4",
        "dataset.batch_size=4",
        "dataset.cache_in_memory=false",
        "training.epochs=1",
        "training.unmask_steps=2",
        "training.save_samples_every_n_epochs=1",
        "training.num_visual_samples=2",
        "logging.log_every_n_steps=1",
        "logging.plot_every_n_steps=2",
        "logging.plot_dpi=100",
    ]

    dual_cfg = load_config(PHASE2_CONFIG, overrides=base_overrides + ["experiment.run_name=dual_smoke"])
    dual_summary = train_dual_ocr(dual_cfg)
    dual_dir = Path(dual_summary["run_dir"])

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
    ):
        p = dual_dir / rel
        assert p.is_file(), f"Missing artifact: {p}"
        if p.suffix == ".jpg":
            with Image.open(p) as img:
                assert img.format == "JPEG"

    ar_cfg = load_config(PHASE2_CONFIG, overrides=base_overrides + ["experiment.run_name=ar_smoke"])
    ar_summary = train_autoregressive_baseline(ar_cfg)
    ar_dir = Path(ar_summary["run_dir"])
    assert (ar_dir / "checkpoints" / "best.pt").is_file()
    assert (ar_dir / "plots" / "loss_curves.jpg").is_file()

    comp_path = save_ocr_benchmark_comparison_plot(
        {"Dual-Space Looped": dual_summary, "Autoregressive": ar_summary},
        output_path=tmp_path / "comparison_dual_vs_ar.jpg",
        dpi=100,
    )
    assert comp_path.is_file()
    with Image.open(comp_path) as img:
        assert img.format == "JPEG"
