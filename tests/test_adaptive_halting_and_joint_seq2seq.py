"""Unit tests for Milestone 6: Dynamic adaptive halting & joint Vision+Audio LoopedT5Seq2Seq."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
from transformers import T5Config

from src.core import LoopedBlock
from src.models import LoopedConvNeXtFM, LoopedT5Seq2Seq
from src.utils import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_looped_block_adaptive_halting_eval_vs_train() -> None:
    """Adaptive halting stops at min_loops when threshold is high, only during eval()."""
    prelude = nn.Linear(8, 16)
    core = nn.Sequential(nn.LayerNorm(16), nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 16))
    coda = nn.Linear(16, 4)
    block = LoopedBlock(
        prelude=prelude,
        core=core,
        coda=coda,
        hidden_dim=16,
        default_num_loops=4,
    )
    x = torch.randn(2, 5, 8)

    # During eval, high threshold halts strictly at min_loops
    block.eval()
    out_halt = block(x, num_loops=4, halt_threshold=100.0, min_loops=2, return_all_outputs=True)
    assert out_halt.steps_executed == 2
    assert len(out_halt.loop_outputs) == 2

    # Threshold 0.0 runs all loops
    out_full = block(x, num_loops=4, halt_threshold=0.0, min_loops=1, return_all_outputs=True)
    assert out_full.steps_executed == 4
    assert len(out_full.loop_outputs) == 4

    # During train, halting is ignored
    block.train()
    out_train = block(x, num_loops=4, halt_threshold=100.0, min_loops=1, return_all_outputs=True)
    assert out_train.steps_executed == 4
    assert len(out_train.loop_outputs) == 4


def test_convnext_fm_sample_adaptive_and_cuda_parity() -> None:
    """LoopedConvNeXtFM.sample_adaptive returns bounded tensors and valid savings stats."""
    model = LoopedConvNeXtFM(
        in_channels=4,
        image_size=8,
        patch_size=1,
        d_model=32,
        ffn_mult=2,
        core_depth=1,
        default_num_loops=4,
        num_classes=5,
        clamp_range=6.0,
    ).eval()
    labels = torch.tensor([0, 2])
    img_early, st_early = model.sample_adaptive(
        labels, num_steps=4, max_loops=4, min_loops=1, halt_threshold=100.0, cfg_scale=2.0
    )
    assert img_early.shape == (2, 4, 8, 8) and torch.isfinite(img_early).all()
    assert st_early["mean_loops"] == pytest.approx(1.0)
    assert st_early["savings_pct"] == pytest.approx(75.0)
    assert len(st_early["loop_profile"]) == 4

    img_full, st_full = model.sample_adaptive(
        labels, num_steps=4, max_loops=4, min_loops=1, halt_threshold=0.0, cfg_scale=2.0
    )
    assert st_full["mean_loops"] == pytest.approx(4.0)
    assert st_full["savings_pct"] == pytest.approx(0.0)

    if torch.cuda.is_available():
        cm = model.to("cuda").eval()
        ic, sc = cm.sample_adaptive(labels.to("cuda"), num_steps=3, max_loops=3, halt_threshold=100.0)
        assert ic.shape == (2, 4, 8, 8) and torch.isfinite(ic).all()
        assert sc["mean_loops"] == pytest.approx(1.0)


def test_joint_vision_audio_looped_t5_alternating_grads() -> None:
    """LoopedT5Seq2Seq handles alternating vision-only and audio-only batches cleanly."""
    cfg = T5Config(
        vocab_size=64,
        d_model=32,
        d_kv=8,
        d_ff=64,
        num_layers=6,
        num_decoder_layers=2,
        num_heads=4,
        dropout_rate=0.0,
        pad_token_id=0,
        eos_token_id=1,
        decoder_start_token_id=0,
    )
    model = LoopedT5Seq2Seq(
        config_override=cfg,
        prelude_layers=1,
        coda_layers=1,
        default_num_loops=4,
        bptt_steps=2,
        lora_rank=4,
        share_loop_alpha=True,
        share_loop_lora=True,
        vision_in_dim=16,
        audio_in_dim=12,
    )
    model.train()
    ids = torch.randint(2, 60, (2, 6))
    mask = torch.ones_like(ids)
    labels = torch.randint(2, 60, (2, 3))
    vis = torch.randn(2, 5, 16)
    aud = torch.randn(2, 7, 12)

    out_v = model(ids, mask, labels=labels, vision_tokens=vis, num_loops=4)
    out_a = model(ids, mask, labels=labels, audio_tokens=aud, num_loops=4)
    assert out_v.loss is not None and torch.isfinite(out_v.loss)
    assert out_a.loss is not None and torch.isfinite(out_a.loss)
    (out_v.loss + out_a.loss).backward()

    assert model.vision_proj is not None and model.vision_proj.proj[1].weight.grad is not None
    assert model.audio_proj is not None and model.audio_proj.proj[1].weight.grad is not None
    assert model.loop_alpha.grad is not None and torch.isfinite(model.loop_alpha.grad).all()


def test_phase8c_config_loads() -> None:
    """Phase 8C joint vision+audio config loads with valid multi-modal settings."""
    cfg = load_config(REPO_ROOT / "configs" / "phase8c_looped_t5_joint_vision_audio.yaml")
    assert cfg["dataset"]["task"] == "joint_v2t_a2t"
    assert cfg["model"]["vision_in_dim"] == 384
    assert cfg["model"]["audio_in_dim"] == 128
    assert cfg["model"]["share_loop_alpha"] is True
    assert cfg["model"]["bptt_steps"] == 2
