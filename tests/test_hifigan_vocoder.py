"""Offline unit tests for Phase 7.2 Neural HiFi-GAN vocoder wrapper."""

from __future__ import annotations

import wave
from pathlib import Path

import torch
import torch.nn as nn

from src.utils import HiFiGANVocoder, save_waveform_wav


class _DummyHiFiGAN(nn.Module):
    """Minimal dummy mirroring SpeechT5HifiGan [B, T, 80] -> [B, T * 256]."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(80, 256)

    def forward(self, spectrogram: torch.Tensor) -> torch.Tensor:
        b, t, f = spectrogram.shape
        assert f == 80
        return self.proj(spectrogram).reshape(b, t * 256)


def test_hifigan_vocoder_wrapper_and_wav_export(tmp_path: Path) -> None:
    voc = HiFiGANVocoder(vocoder_override=_DummyHiFiGAN())
    assert voc.training is False
    assert all(not p.requires_grad for p in voc.parameters())

    mel = torch.rand(1, 64, 64) * 2.0 - 1.0
    wav = voc.mel_m11_to_waveform(mel)
    assert wav.shape == (64 * 256,)
    assert torch.isfinite(wav).all()
    assert wav.abs().max().item() <= 0.95 + 1e-5

    out_wav = tmp_path / "test_hifigan.wav"
    save_waveform_wav(wav, out_wav, sample_rate=16000)
    assert out_wav.is_file() and out_wav.stat().st_size > 1000
    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 64 * 256
