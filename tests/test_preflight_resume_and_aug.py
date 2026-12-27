"""Unit tests for Milestone 5 pre-flight upgrades: latent aug, resume state, and final configs."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch

from scripts.train_audio_latent_fm import augment_audio_latents
from src.models import LoopedConvNeXt1DFM, LoopedConvNeXtFM, LoopedT5Seq2Seq
from src.utils import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_augment_audio_latents_identity_and_transforms() -> None:
    """augment_audio_latents is exact identity at (0, 0.0) and transforms when enabled."""
    torch.manual_seed(0)
    z = torch.randn(4, 8, 32)
    same = augment_audio_latents(z, time_shift_max=0, frame_mask_prob=0.0)
    assert torch.equal(same, z)

    shifted = augment_audio_latents(z, time_shift_max=8, frame_mask_prob=0.0)
    assert shifted.shape == z.shape and torch.isfinite(shifted).all()
    assert not torch.equal(shifted, z)

    masked = augment_audio_latents(z, time_shift_max=0, frame_mask_prob=0.5)
    assert masked.shape == z.shape and torch.isfinite(masked).all()
    assert (masked == 0.0).any()


def test_full_resume_state_roundtrip_convnext_models(tmp_path: Path) -> None:
    """Model, EMA, optimizer, and scheduler state dicts round-trip cleanly via checkpoint."""
    for builder in (
        lambda: LoopedConvNeXtFM(in_channels=4, image_size=8, patch_size=1, d_model=32, ffn_mult=2, core_depth=1, bptt_steps=1, num_classes=4),
        lambda: LoopedConvNeXt1DFM(in_channels=8, seq_len=16, d_model=32, ffn_mult=2, core_depth=1, bptt_steps=1, num_classes=4),
    ):
        m1 = builder()
        ema1 = copy.deepcopy(m1)
        opt1 = torch.optim.AdamW(m1.parameters(), lr=1e-3)
        sch1 = torch.optim.lr_scheduler.LambdaLR(opt1, lambda s: 0.9 ** s)
        # Take one dummy step so optimizer state is non-empty
        for p in m1.parameters():
            p.grad = torch.ones_like(p) * 1e-3
        opt1.step()
        sch1.step()

        ckpt_path = tmp_path / f"{m1.__class__.__name__}_last.pt"
        torch.save(
            {
                "epoch": 3,
                "global_step": 120,
                "best_val_loss": 0.42,
                "model_state_dict": m1.state_dict(),
                "ema_state_dict": ema1.state_dict(),
                "optimizer_state_dict": opt1.state_dict(),
                "scheduler_state_dict": sch1.state_dict(),
            },
            ckpt_path,
        )

        m2 = builder()
        ema2 = copy.deepcopy(m2)
        opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
        sch2 = torch.optim.lr_scheduler.LambdaLR(opt2, lambda s: 0.9 ** s)
        loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        m2.load_state_dict(loaded["model_state_dict"])
        ema2.load_state_dict(loaded["ema_state_dict"])
        opt2.load_state_dict(loaded["optimizer_state_dict"])
        sch2.load_state_dict(loaded["scheduler_state_dict"])
        assert loaded["epoch"] == 3 and loaded["global_step"] == 120
        assert sch2.get_last_lr() == sch1.get_last_lr()


def test_final_long_configs_and_phase8b_budgets() -> None:
    """All Option A final long-run configs and Phase 8B load cleanly with expected settings."""
    cfg_img = load_config(REPO_ROOT / "configs" / "final_long_image_convnext28m_flowers128.yaml")
    m_img = LoopedConvNeXtFM.from_config(cfg_img)
    p_img = sum(p.numel() for p in m_img.parameters())
    assert 26_000_000 <= p_img <= 30_000_000
    assert m_img.loop_engine.bptt_steps == 2

    cfg_aud = load_config(REPO_ROOT / "configs" / "final_long_audio_encodec_esc50.yaml")
    m_aud = LoopedConvNeXt1DFM.from_config(cfg_aud)
    p_aud = sum(p.numel() for p in m_aud.parameters())
    assert 11_000_000 <= p_aud <= 15_000_000
    assert m_aud.loop_engine.bptt_steps == 2

    cfg_8b = load_config(REPO_ROOT / "configs" / "phase8b_looped_t5_dinov2_v2t.yaml")
    cfg_seq = load_config(REPO_ROOT / "configs" / "final_long_seq2seq_t5_dinov2.yaml")
    assert cfg_8b["model"]["share_loop_alpha"] is True
    assert cfg_8b["model"]["share_loop_lora"] is True
    assert cfg_8b["model"]["bptt_steps"] == 2
    assert cfg_seq["model"]["share_loop_alpha"] is True
    assert cfg_seq["model"]["bptt_steps"] == 2
