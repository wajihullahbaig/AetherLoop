"""Unit tests for Phase 5: halting/entropy utilities and cross-modal synthesis dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from scripts.visualize_loops import generate_cross_modal_summary
from src.core import (
    EntropyHaltingGate,
    compute_prediction_entropy,
    compute_state_delta_ratio,
    select_optimal_loop_depth,
)


def test_halting_metrics_and_gate() -> None:
    """State delta ratio, prediction entropy, optimal T*, and EntropyHaltingGate behave cleanly."""
    h_prev = torch.ones(2, 8, 16)
    h_same = torch.ones(2, 8, 16)
    h_diff = torch.zeros(2, 8, 16)

    assert torch.allclose(compute_state_delta_ratio(h_prev, h_same), torch.zeros(2), atol=1e-5)
    assert (compute_state_delta_ratio(h_prev, h_diff) > 0.9).all()

    # Uniform logits -> entropy ~ 1.0; peaked logits -> entropy ~ 0.0
    uniform = torch.zeros(2, 4, 10)
    peaked = torch.full((2, 4, 10), -20.0)
    peaked[:, :, 0] = 20.0
    assert compute_prediction_entropy(uniform).mean().item() == pytest.approx(1.0, abs=1e-3)
    assert compute_prediction_entropy(peaked).mean().item() < 0.01

    assert select_optimal_loop_depth([1.0, 0.8, 0.72, 0.719], min_relative_gain=0.01) == 3
    assert select_optimal_loop_depth([1.0, 0.995, 0.99], min_relative_gain=0.01) == 1

    gate_seq = EntropyHaltingGate(hidden_dim=16, channel_dim=-1)
    p_seq = gate_seq(torch.randn(3, 6, 16))
    assert p_seq.shape == (3,)
    assert ((p_seq > 0.0) & (p_seq < 1.0)).all()

    gate_sp = EntropyHaltingGate(hidden_dim=8, channel_dim=1)
    p_sp = gate_sp(torch.randn(3, 8, 4, 4))
    assert p_sp.shape == (3,)


def test_generate_cross_modal_summary_exports_valid_jpeg(tmp_path: Path) -> None:
    """generate_cross_modal_summary aggregates synthetic JSONLs and writes a valid JPEG."""
    runs: dict[str, Path] = {}
    for name, losses in (
        ("Vision", [0.10, 0.08, 0.07, 0.065]),
        ("Audio", [0.30, 0.22, 0.20, 0.195]),
    ):
        rdir = tmp_path / name
        rdir.mkdir()
        record = {
            "step": 100,
            "split": "val",
            "vram_mb": 1024.0,
            "core_grad_norm": 0.25,
            "loop_loss_t1": losses[0],
            "loop_loss_t2": losses[1],
            "loop_loss_t3": losses[2],
            "loop_loss_t4": losses[3],
        }
        (rdir / "metrics.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
        runs[name] = rdir

    out_jpg, summaries = generate_cross_modal_summary(
        runs, output_path=tmp_path / "summary.jpg", dpi=100
    )
    assert out_jpg.is_file()
    with Image.open(out_jpg) as img:
        assert img.format == "JPEG"
    assert summaries["Vision"]["optimal_t"] == 4
    assert summaries["Audio"]["rel_gain_pct"] == pytest.approx(35.0, abs=0.1)
