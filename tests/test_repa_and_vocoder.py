"""Unit tests for REPA frozen DINOv2 teacher, DINOv2-FID, and Phase 7 Griffin-Lim vocoder."""

from __future__ import annotations

import wave
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from src.priors.repa_teacher import (
    FrozenDINOv2Teacher,
    REPAProjectionLoss,
    compute_dinov2_fid,
)
from src.utils.vocoder import mel_m11_to_waveform, save_waveform_wav


class _MockViTBackbone(nn.Module):
    """Offline mock mimicking timm DINOv2 forward_features -> [B, 1+4*4, 32]."""

    def __init__(self, embed_dim: int = 32, grid: int = 4) -> None:
        super().__init__()
        self.num_features = embed_dim
        self.grid = grid
        self.proj = nn.Linear(3 * 4 * 4, embed_dim)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        pooled = nn.functional.adaptive_avg_pool2d(x, (self.grid, self.grid))  # [B, 3, 4, 4]
        tok = self.proj(pooled.flatten(1)).unsqueeze(1)  # [B, 1, D]
        return tok.expand(b, 1 + self.grid * self.grid, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)[:, 0, :]


def test_repa_teacher_and_loss_finite_grads() -> None:
    teacher = FrozenDINOv2Teacher(
        img_size=32,
        backbone_override=_MockViTBackbone(embed_dim=32, grid=4),
        embed_dim_override=32,
    )
    assert all(not p.requires_grad for p in teacher.parameters())

    clean = torch.rand(2, 3, 32, 32) * 2.0 - 1.0
    cls_vec = teacher.extract_cls(clean)
    assert cls_vec.shape == (2, 32)
    grid = teacher.extract_patch_grid(clean, target_grid=(8, 8))
    assert grid.shape == (2, 32, 8, 8)

    repa = REPAProjectionLoss(student_channels=48, teacher_dim=32)
    student = torch.randn(2, 48, 8, 8, requires_grad=True)
    loss = repa(student, grid)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert student.grad is not None and torch.isfinite(student.grad).all()

    fid_same = compute_dinov2_fid(teacher, clean, clean, batch_size=2)
    assert fid_same == pytest.approx(0.0, abs=1e-4)


def test_griffin_lim_vocoder_exports_valid_wav(tmp_path: Path) -> None:
    mel = torch.randn(1, 64, 64).clamp(-1.0, 1.0)
    wav = mel_m11_to_waveform(mel, sample_rate=16000, n_fft=512, hop_length=256, n_mels=64, n_iter=8)
    assert wav.ndim == 1 and wav.numel() > 1000
    assert torch.isfinite(wav).all()
    assert wav.abs().max().item() <= 1.0

    out_wav = save_waveform_wav(wav, tmp_path / "sample.wav", sample_rate=16000)
    assert out_wav.is_file() and out_wav.stat().st_size > 1000
    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1
        assert wf.getnframes() == wav.numel()
