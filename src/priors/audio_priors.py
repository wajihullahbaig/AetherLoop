"""Frozen classical audio signal-processing priors: STFT, Mel filterbanks, and HPSS.

Implemented in pure PyTorch with zero trainable parameters (buffers only) so it
runs identically on CPU and CUDA without requiring external audio backends, and
upcasts internal FFT/log math to ``float32`` for ``bfloat16``-safe training.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def _hz_to_mel(freq_hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + freq_hz / 700.0)


def _mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


@dataclass
class STFTOutput:
    """Magnitude, phase, and complex STFT tensors."""

    magnitude: torch.Tensor     # [B, F, T_frames]
    phase: torch.Tensor         # [B, F, T_frames] in [-pi, pi]
    complex_spec: torch.Tensor  # [B, F, T_frames] complex64


class STFTTransform(nn.Module):
    """Frozen Short-Time Fourier Transform (STFT / iSTFT) with Hann window.

    Input:  ``[B, T_samples]`` or ``[B, 1, T_samples]``
    Output: ``STFTOutput`` with ``magnitude`` and ``phase`` of shape ``[B, n_fft//2+1, T_frames]``
    """

    def __init__(
        self,
        n_fft: int = 512,
        hop_length: int = 160,
        win_length: int | None = None,
        eps: float = 1e-7,
    ) -> None:
        super().__init__()
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.win_length = int(win_length) if win_length is not None else self.n_fft
        self.eps = float(eps)
        self.register_buffer("window", torch.hann_window(self.win_length, dtype=torch.float32))

    def forward(self, waveform: torch.Tensor) -> STFTOutput:
        if waveform.ndim == 3 and waveform.shape[1] == 1:
            wav = waveform.squeeze(1)
        elif waveform.ndim == 2:
            wav = waveform
        else:
            raise ValueError(
                f"Expected waveform [B, T] or [B, 1, T], got shape {tuple(waveform.shape)}."
            )

        orig_dtype = waveform.dtype
        wav_f32 = wav.float()
        win = self.window.to(device=wav_f32.device, dtype=torch.float32)
        spec = torch.stft(
            wav_f32,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=win,
            center=True,
            return_complex=True,
        )
        mag = torch.sqrt(spec.real * spec.real + spec.imag * spec.imag + self.eps)
        phase = torch.atan2(spec.imag, spec.real + self.eps)
        return STFTOutput(
            magnitude=mag.to(dtype=orig_dtype),
            phase=phase.to(dtype=orig_dtype),
            complex_spec=spec,
        )

    def inverse(
        self,
        magnitude: torch.Tensor,
        phase: torch.Tensor,
        length: int | None = None,
    ) -> torch.Tensor:
        """Reconstruct time-domain waveform ``[B, T_samples]`` from magnitude and phase."""
        mag = magnitude.float()
        ph = phase.float()
        spec = torch.complex(mag * torch.cos(ph), mag * torch.sin(ph))
        win = self.window.to(device=mag.device, dtype=torch.float32)
        return torch.istft(
            spec,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=win,
            center=True,
            length=length,
        )


class MelFilterbank(nn.Module):
    """Frozen triangular Mel filterbank projecting linear STFT magnitude to log-Mel.

    Input:  ``[B, n_fft//2 + 1, T_frames]``
    Output: ``[B, n_mels, T_frames]``
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 512,
        n_mels: int = 64,
        f_min: float = 0.0,
        f_max: float | None = None,
        log_compress: bool = True,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.n_mels = int(n_mels)
        self.f_min = float(f_min)
        self.f_max = float(f_max) if f_max is not None else float(sample_rate) / 2.0
        self.log_compress = bool(log_compress)
        self.eps = float(eps)

        n_freqs = self.n_fft // 2 + 1
        fft_freqs = torch.linspace(0.0, self.sample_rate / 2.0, steps=n_freqs)
        mel_min = _hz_to_mel(torch.tensor(self.f_min))
        mel_max = _hz_to_mel(torch.tensor(self.f_max))
        mel_points = torch.linspace(mel_min.item(), mel_max.item(), steps=self.n_mels + 2)
        hz_points = _mel_to_hz(mel_points)

        fb = torch.zeros((self.n_mels, n_freqs), dtype=torch.float32)
        for m in range(self.n_mels):
            f_left, f_center, f_right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
            up_slope = (fft_freqs - f_left) / (f_center - f_left).clamp(min=1e-6)
            down_slope = (f_right - fft_freqs) / (f_right - f_center).clamp(min=1e-6)
            fb[m] = torch.minimum(up_slope, down_slope).clamp(min=0.0)

        # Area normalization (Slaney-style) so filterbank energy is well-scaled.
        enorm = 2.0 / (hz_points[2 : self.n_mels + 2] - hz_points[: self.n_mels]).clamp(min=1e-6)
        fb = fb * enorm.unsqueeze(1)
        self.register_buffer("fb", fb)

    def forward(self, magnitude: torch.Tensor) -> torch.Tensor:
        orig_dtype = magnitude.dtype
        mag = magnitude.float()
        fb = self.fb.to(device=mag.device, dtype=torch.float32)
        mel = torch.einsum("mf,bft->bmt", fb, mag)
        if self.log_compress:
            mel = torch.log(mel.clamp(min=self.eps))
        return mel.to(dtype=orig_dtype)


class HPSSPrior(nn.Module):
    """Frozen Harmonic-Percussive Source Separation (HPSS) via median filtering.

    Separates a 2D magnitude/Mel spectrogram into horizontal (harmonic/tonal) and
    vertical (percussive/transient) envelopes using soft Wiener masking.

    Input:  ``[B, 1, F, T]`` or ``[B, F, T]`` (non-negative spectrogram or shifted log-Mel)
    Output: ``[B, 2, F, T]`` (channel 0 = harmonic envelope, channel 1 = percussive envelope)
    """

    def __init__(
        self,
        harmonic_kernel: int = 11,
        percussive_kernel: int = 11,
        wiener_power: float = 2.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if harmonic_kernel % 2 == 0 or percussive_kernel % 2 == 0:
            raise ValueError("HPSS median kernel sizes must be odd integers.")
        self.harmonic_kernel = int(harmonic_kernel)
        self.percussive_kernel = int(percussive_kernel)
        self.wiener_power = float(wiener_power)
        self.eps = float(eps)

    @staticmethod
    def _median_1d(x: torch.Tensor, kernel_size: int, dim: int) -> torch.Tensor:
        """Apply a 1D sliding median filter along ``dim`` (``-1`` for time, ``-2`` for freq)."""
        pad = kernel_size // 2
        if dim == -1:
            padded = F.pad(x, (pad, pad, 0, 0), mode="reflect" if x.shape[-1] > pad else "replicate")
            windows = padded.unfold(dimension=-1, size=kernel_size, step=1)
        elif dim == -2:
            padded = F.pad(x, (0, 0, pad, pad), mode="reflect" if x.shape[-2] > pad else "replicate")
            windows = padded.unfold(dimension=-2, size=kernel_size, step=1)
        else:
            raise ValueError(f"Unsupported median dim {dim}.")
        return windows.median(dim=-1).values

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        orig_dtype = spec.dtype
        if spec.ndim == 3:
            s = spec.unsqueeze(1).float()
        elif spec.ndim == 4:
            s = spec.float()
        else:
            raise ValueError(f"Expected 3D [B, F, T] or 4D [B, 1, F, T], got {tuple(spec.shape)}.")

        # Shift to strictly non-negative domain if log-compressed input has negative values.
        min_val = s.amin(dim=(-2, -1), keepdim=True).clamp(max=0.0)
        s_pos = (s - min_val).clamp(min=0.0)

        h_med = self._median_1d(s_pos, self.harmonic_kernel, dim=-1)
        p_med = self._median_1d(s_pos, self.percussive_kernel, dim=-2)

        h_pow = h_med.pow(self.wiener_power)
        p_pow = p_med.pow(self.wiener_power)
        denom = h_pow + p_pow + self.eps

        m_h = h_pow / denom
        m_p = p_pow / denom

        harmonic = m_h * s_pos + min_val * m_h
        percussive = m_p * s_pos + min_val * m_p
        return torch.cat([harmonic, percussive], dim=1).to(dtype=orig_dtype)


class AudioPriorExtractor(nn.Module):
    """Unified frozen classical audio prior bank (STFT + log-Mel + optional HPSS envelopes).

    Produces ``[B, out_channels, n_mels, T_frames]`` anchors for ``AudioLoop-DiT``.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 512,
        hop_length: int = 160,
        n_mels: int = 64,
        use_hpss: bool = True,
        hpss_kernel: int = 11,
    ) -> None:
        super().__init__()
        self.stft = STFTTransform(n_fft=n_fft, hop_length=hop_length)
        self.mel = MelFilterbank(
            sample_rate=sample_rate,
            n_fft=n_fft,
            n_mels=n_mels,
            log_compress=True,
        )
        self.use_hpss = bool(use_hpss)
        self.hpss = (
            HPSSPrior(harmonic_kernel=hpss_kernel, percussive_kernel=hpss_kernel)
            if self.use_hpss
            else None
        )

    @property
    def out_channels(self) -> int:
        return 3 if self.use_hpss else 1

    def extract_from_mel(self, log_mel: torch.Tensor) -> torch.Tensor:
        """Compute classical HPSS harmonic/percussive anchors directly from a Mel tensor.

        Input:  ``[B, 1, n_mels, T_frames]``
        Output: ``[B, out_channels, n_mels, T_frames]``
        """
        if self.hpss is None:
            return log_mel
        hpss_env = self.hpss(log_mel)  # [B, 2, F, T]
        return torch.cat([log_mel, hpss_env], dim=1)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Extract log-Mel + optional HPSS harmonic/percussive channels from raw audio.

        Input:  ``[B, T_samples]`` or ``[B, 1, T_samples]``
        Output: ``[B, out_channels, n_mels, T_frames]``
        """
        stft_out = self.stft(waveform)
        log_mel = self.mel(stft_out.magnitude).unsqueeze(1)  # [B, 1, n_mels, T_frames]
        return self.extract_from_mel(log_mel)


def compute_spectral_convergence(
    pred_mag: torch.Tensor,
    target_mag: torch.Tensor,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Compute Spectral Convergence ``||target - pred||_F / (||target||_F + eps)``."""
    diff_norm = torch.linalg.vector_norm((target_mag - pred_mag).float(), ord=2)
    tgt_norm = torch.linalg.vector_norm(target_mag.float(), ord=2)
    return diff_norm / (tgt_norm + eps)


def compute_log_mel_l1(
    pred_log_mel: torch.Tensor,
    target_log_mel: torch.Tensor,
) -> torch.Tensor:
    """Compute L1 distance between predicted and target log-Mel spectrograms."""
    return F.l1_loss(pred_log_mel.float(), target_log_mel.float())
