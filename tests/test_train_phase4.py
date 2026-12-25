"""End-to-end smoke test for Milestone 4.3 & 4.4: AudioLoop-DiT training, spectrogram JPGs, and FLOPs."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from scripts.train_audio import train_audio_loop_dit
from src.utils import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE4_CONFIG = REPO_ROOT / "configs" / "phase4_audio_loop.yaml"


def test_phase4_audio_loop_dit_training_and_flops_smoke(tmp_path: Path) -> None:
    """Minimal 1-epoch CPU run produces logs, checkpoints, spectrogram panel, and FLOPs JPG."""
    cfg = load_config(
        PHASE4_CONFIG,
        overrides=[
            f"experiment.output_root={tmp_path.as_posix()}",
            "experiment.run_name=audio_smoke",
            "compute.device=cpu",
            "compute.precision=float32",
            "audio.n_mels=32",
            "audio.n_frames=32",
            "priors.hpss_kernel=5",
            "model.mel_bins=32",
            "model.time_frames=32",
            "model.d_model=64",
            "model.n_heads=4",
            "model.ffn_mult=2",
            "model.core_depth=1",
            "model.num_loops=2",
            "dataset.train_samples=16",
            "dataset.val_samples=8",
            "dataset.batch_size=8",
            "dataset.cache_in_memory=false",
            "training.epochs=1",
            "training.num_inference_steps=4",
            "training.save_samples_every_n_epochs=1",
            "training.num_visual_samples=4",
            "logging.log_every_n_steps=1",
            "logging.plot_every_n_steps=2",
            "logging.plot_dpi=100",
        ],
    )

    summary = train_audio_loop_dit(cfg, run_flops_benchmark=True)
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
