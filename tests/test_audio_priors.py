"""Unit tests for Milestone 4.1: frozen classical audio priors (STFT, Mel, HPSS)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from src.priors import (
    AudioPriorExtractor,
    HPSSPrior,
    MelFilterbank,
    STFTTransform,
    compute_log_mel_l1,
    compute_spectral_convergence,
)
from src.utils import amp_autocast, load_config, set_global_seed

REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE4_CONFIG = REPO_ROOT / "configs" / "phase4_audio_loop.yaml"


def test_audio_priors_have_zero_trainable_parameters() -> None:
    """All classical audio prior modules must be strictly frozen (0 trainable params)."""
    modules = [
        STFTTransform(),
        MelFilterbank(),
        HPSSPrior(),
        AudioPriorExtractor(use_hpss=True),
        AudioPriorExtractor(use_hpss=False),
    ]
    for mod in modules:
        assert sum(p.numel() for p in mod.parameters()) == 0


def test_stft_forward_and_inverse_reconstruction() -> None:
    """STFT followed by iSTFT accurately reconstructs a clean waveform."""
    set_global_seed(7)
    stft = STFTTransform(n_fft=512, hop_length=160)
    t = torch.linspace(0.0, 1.0, steps=16000)
    wav = (0.5 * torch.sin(2.0 * math.pi * 440.0 * t)).unsqueeze(0)  # [1, 16000]

    out = stft(wav)
    assert out.magnitude.shape[0] == 1
    assert out.magnitude.shape[1] == 257
    assert out.phase.shape == out.magnitude.shape
    assert torch.isfinite(out.magnitude).all()
    assert torch.isfinite(out.phase).all()

    reconstructed = stft.inverse(out.magnitude, out.phase, length=wav.shape[1])
    assert reconstructed.shape == wav.shape
    assert torch.allclose(reconstructed[:, 512:-512], wav[:, 512:-512], atol=1e-3)


def test_hpss_separates_harmonic_tone_and_percussive_impulse() -> None:
    """HPSS routes horizontal tonal lines to harmonic channel and vertical impulses to percussive."""
    hpss = HPSSPrior(harmonic_kernel=9, percussive_kernel=9)

    # Pure horizontal line (harmonic tone across time at frequency bin 16)
    harm_spec = torch.zeros(1, 1, 32, 32)
    harm_spec[:, :, 16, :] = 1.0
    out_h = hpss(harm_spec)
    assert out_h.shape == (1, 2, 32, 32)
    assert out_h[:, 0].sum().item() > 5.0 * out_h[:, 1].sum().item()

    # Pure vertical impulse (broadband transient click at frame 16)
    perc_spec = torch.zeros(1, 1, 32, 32)
    perc_spec[:, :, :, 16] = 1.0
    out_p = hpss(perc_spec)
    assert out_p[:, 1].sum().item() > 5.0 * out_p[:, 0].sum().item()


def test_audio_prior_extractor_from_config_kpis_and_cuda_bf16() -> None:
    """AudioPriorExtractor loads from phase4 YAML, preserves finite grads, and matches CPU/CUDA."""
    set_global_seed(42)
    cfg = load_config(PHASE4_CONFIG)
    a_cfg = cfg["audio"]
    p_cfg = cfg["priors"]

    extractor_cpu = AudioPriorExtractor(
        sample_rate=a_cfg["sample_rate"],
        n_fft=a_cfg["n_fft"],
        hop_length=a_cfg["hop_length"],
        n_mels=a_cfg["n_mels"],
        use_hpss=p_cfg["use_hpss"],
        hpss_kernel=p_cfg["hpss_kernel"],
    )
    assert extractor_cpu.out_channels == 3

    wav_cpu = torch.randn(2, 16000, requires_grad=True)
    priors_cpu = extractor_cpu(wav_cpu)
    assert priors_cpu.shape[0] == 2
    assert priors_cpu.shape[1] == 3
    assert priors_cpu.shape[2] == a_cfg["n_mels"]
    assert torch.isfinite(priors_cpu).all()

    priors_cpu.pow(2).mean().backward()
    assert wav_cpu.grad is not None and torch.isfinite(wav_cpu.grad).all()

    # Audio KPIs
    assert compute_spectral_convergence(priors_cpu[:, 0], priors_cpu[:, 0]).item() == pytest.approx(
        0.0, abs=1e-6
    )
    assert compute_log_mel_l1(priors_cpu[:, 0], priors_cpu[:, 0]).item() == pytest.approx(
        0.0, abs=1e-6
    )

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available; verified CPU path.")

    extractor_cuda = AudioPriorExtractor(
        sample_rate=a_cfg["sample_rate"],
        n_fft=a_cfg["n_fft"],
        hop_length=a_cfg["hop_length"],
        n_mels=a_cfg["n_mels"],
        use_hpss=p_cfg["use_hpss"],
        hpss_kernel=p_cfg["hpss_kernel"],
    ).to("cuda")
    wav_cuda = wav_cpu.detach().to("cuda")
    priors_cuda = extractor_cuda(wav_cuda)
    assert torch.allclose(priors_cpu.detach(), priors_cuda.cpu(), atol=1e-3, rtol=1e-3)

    with amp_autocast(torch.device("cuda"), "bfloat16"):
        priors_bf16 = extractor_cuda(wav_cuda)
    assert torch.isfinite(priors_bf16).all()
