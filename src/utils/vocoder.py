"""Phase 7: Lightweight Griffin-Lim Audio Vocoder (Mel Spectrogram -> Playable WAV).

Converts normalized ``[-1, 1]`` log-Mel spectrograms produced by ``AudioLoopDiT``
or ``UnifiedAetherLoop`` back into time-domain 16 kHz PCM ``.wav`` files using
``torchaudio.transforms.InverseMelScale`` + ``GriffinLim`` (zero extra trained
weights required).
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def mel_m11_to_waveform(
    mel_m11: torch.Tensor,
    *,
    sample_rate: int = 16000,
    n_fft: int = 512,
    hop_length: int = 256,
    n_mels: int = 64,
    n_iter: int = 32,
) -> torch.Tensor:
    """Invert a normalized log-Mel spectrogram ``[1, F, T]`` or ``[F, T]`` to 1D waveform.

    Output: ``[num_samples]`` float32 waveform peak-normalized to ``[-0.95, 0.95]``.
    """
    import torchaudio.transforms as T

    from src.data.audio_dataset import denormalize_log_mel

    spec = mel_m11.detach().float().cpu()
    if spec.ndim == 3:
        spec = spec.squeeze(0)
    if spec.ndim != 2:
        raise ValueError(f"Expected 2D [F, T] or 3D [1, F, T] spectrogram, got {tuple(mel_m11.shape)}.")

    if spec.shape[0] != n_mels:
        spec = F.interpolate(
            spec.unsqueeze(0).unsqueeze(0),
            size=(n_mels, spec.shape[1]),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).squeeze(0)

    log_mel = denormalize_log_mel(spec)
    mel_lin = torch.exp(log_mel).clamp(min=1e-7, max=1e4)

    inv_mel = T.InverseMelScale(
        n_stft=n_fft // 2 + 1,
        n_mels=n_mels,
        sample_rate=sample_rate,
    )
    griffin_lim = T.GriffinLim(
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        power=1.0,
        n_iter=n_iter,
    )

    mag_spec = inv_mel(mel_lin).clamp(min=1e-7)
    wav = griffin_lim(mag_spec)
    peak = wav.abs().max().clamp(min=1e-6)
    return (wav / peak * 0.95).clamp(-1.0, 1.0)


def save_waveform_wav(waveform: torch.Tensor, output_path: str | Path, sample_rate: int = 16000) -> Path:
    """Write a mono float32 waveform ``[T]`` in ``[-1, 1]`` to a 16-bit PCM ``.wav`` file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = waveform.detach().float().cpu().clamp(-1.0, 1.0).numpy()
    pcm16 = (arr * 32767.0).astype(np.int16)
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return out
