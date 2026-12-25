"""Unit tests for Milestone 0.2: ExperimentLogger and headless JPG MetricsPlotter."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
import torch
from PIL import Image

from src.utils import (
    ExperimentLogger,
    MetricsPlotter,
    compute_ema,
    create_run_dir,
    format_eta,
    get_peak_vram_mb,
    load_config,
    read_metrics_jsonl,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = REPO_ROOT / "configs" / "base.yaml"


def test_format_eta_and_ema() -> None:
    """ETA formatting and EMA smoothing handle edge cases and normal sequences."""
    assert format_eta(None) == "--"
    assert format_eta(42) == "42s"
    assert format_eta(125) == "02m 05s"
    assert format_eta(3665) == "01h 01m 05s"

    ema = compute_ema([1.0, 2.0, 3.0], alpha=0.5)
    assert ema == pytest.approx([1.0, 1.5, 2.25])
    assert compute_ema([], alpha=0.2) == []

    with pytest.raises(ValueError, match="alpha"):
        compute_ema([1.0], alpha=0.0)


def test_logger_writes_log_csv_jsonl_and_handles_dynamic_columns(tmp_path: Path) -> None:
    """Logger writes train.log, metrics.jsonl, and dynamically-expanded metrics.csv."""
    cfg = load_config(
        BASE_CONFIG,
        overrides=[
            f"experiment.output_root={tmp_path.as_posix()}",
            "experiment.phase=phase0_log_test",
            "experiment.run_name=logger_check",
        ],
    )
    run_paths = create_run_dir(cfg, timestamp="20261225_151800")

    with ExperimentLogger(run_paths, console=False) as logger:
        logger.info("Starting synthetic test run")
        logger.log_metrics(
            step=1,
            epoch=0,
            split="train",
            metrics={
                "loss": torch.tensor(1.5),
                "loop_loss_t1": 1.8,
                "loop_loss_t2": 1.4,
                "lr": 1e-3,
                "grad_norm": 0.9,
                "vram_mb": get_peak_vram_mb(torch.device("cpu")),
                "samples_per_sec": 120.5,
            },
            eta_seconds=95.0,
        )
        # Introduce a new KPI column on a later validation step to test dynamic CSV expansion.
        logger.log_metrics(
            step=2,
            epoch=0,
            split="val",
            metrics={
                "loss": 1.2,
                "loop_loss_t1": 1.5,
                "loop_loss_t2": 1.1,
                "iou": 0.72,
            },
        )

    assert run_paths.log_file.is_file()
    log_text = run_paths.log_file.read_text(encoding="utf-8")
    assert "Starting synthetic test run" in log_text
    assert "[train] | epoch=0 | step=1" in log_text
    assert "eta=01m 35s" in log_text
    assert "[val] | epoch=0 | step=2" in log_text

    records = read_metrics_jsonl(run_paths.metrics_jsonl)
    assert len(records) == 2
    assert records[0]["loss"] == pytest.approx(1.5)
    assert records[1]["iou"] == pytest.approx(0.72)

    with run_paths.metrics_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert "iou" in rows[0]
    assert rows[0]["iou"] == ""
    assert float(rows[1]["iou"]) == pytest.approx(0.72)


def test_plotter_exports_valid_jpegs(tmp_path: Path) -> None:
    """MetricsPlotter renders loss_curves.jpg, per_loop_loss.jpg, and metrics_overview.jpg."""
    cfg = load_config(
        BASE_CONFIG,
        overrides=[
            f"experiment.output_root={tmp_path.as_posix()}",
            "experiment.phase=phase0_plot_test",
            "experiment.run_name=plotter_check",
        ],
    )
    run_paths = create_run_dir(cfg, timestamp="20261225_151900")

    with ExperimentLogger(run_paths, console=False) as logger:
        for step in range(1, 11):
            base_loss = 2.0 / (1.0 + 0.2 * step)
            logger.log_metrics(
                step=step,
                epoch=step // 5,
                split="train",
                metrics={
                    "loss": base_loss,
                    "loop_loss_t1": base_loss * 1.25,
                    "loop_loss_t2": base_loss * 1.10,
                    "loop_loss_t4": base_loss * 0.92,
                    "lr": 1e-3 * (0.95**step),
                    "grad_norm": 1.2 / (1.0 + 0.05 * step),
                    "core_grad_norm": 0.8 / (1.0 + 0.05 * step),
                    "vram_mb": 512.0 + 4.0 * step,
                    "samples_per_sec": 240.0 + step,
                    "iou": 0.4 + 0.04 * step,
                },
            )
            if step % 2 == 0:
                logger.log_metrics(
                    step=step,
                    epoch=step // 5,
                    split="val",
                    metrics={
                        "loss": base_loss * 1.05,
                        "iou": 0.38 + 0.04 * step,
                    },
                )

    plotter = MetricsPlotter(
        plots_dir=run_paths.plots,
        dpi=cfg["logging"]["plot_dpi"],
        ema_alpha=cfg["logging"]["ema_alpha"],
    )
    outputs = plotter.plot_from_jsonl(run_paths.metrics_jsonl)

    expected_names = {
        "loss_curves": "loss_curves.jpg",
        "per_loop_loss": "per_loop_loss.jpg",
        "metrics_overview": "metrics_overview.jpg",
    }
    assert set(outputs.keys()) == set(expected_names.keys())

    for key, filename in expected_names.items():
        img_path = outputs[key]
        assert img_path.name == filename
        assert img_path.is_file()
        assert img_path.stat().st_size > 1000
        with Image.open(img_path) as img:
            assert img.format == "JPEG"
            assert img.width > 100 and img.height > 100


def test_plotter_handles_empty_records_gracefully(tmp_path: Path) -> None:
    """MetricsPlotter still renders clean placeholder JPGs when no records exist yet."""
    plotter = MetricsPlotter(plots_dir=tmp_path / "plots", dpi=100, ema_alpha=0.2)
    outputs = plotter.plot_all([])
    for img_path in outputs.values():
        assert img_path.is_file()
        with Image.open(img_path) as img:
            assert img.format == "JPEG"
