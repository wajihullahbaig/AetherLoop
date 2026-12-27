"""Phase 7: Audio Vocoders (Griffin-Lim Baseline & Pretrained Neural HiFi-GAN).

Converts normalized ``[-1, 1]`` log-Mel spectrograms produced by ``AudioLoopDiT``
or ``UnifiedAetherLoop`` back into playable 16 kHz PCM ``.wav`` files using either:
  - **Griffin-Lim** (Phase 7.1): zero-weight classical STFT inversion baseline.
  - **SpeechT5 HiFi-GAN** (Phase 7.2): lightweight (~51 MB) pretrained neural
    HiFi-GAN vocoder (``microsoft/speecht5_hifigan``) built into ``transformers``.
"""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class HiFiGANVocoder(nn.Module):
    """Frozen pretrained 16 kHz neural HiFi-GAN vocoder (``microsoft/speecht5_hifigan``).

    Accepts AetherLoop normalized natural-log Mel spectrograms ``[F, T]`` or
    ``[1, F, T]`` in ``[-1, 1]``, adapts them to 80-bin ``log10`` Mel frames
    ``[1, T, 80]``, and synthesizes peak-normalized mono 16 kHz waveforms ``[num_samples]``.
    """

    def __init__(
        self,
        model_name: str = "microsoft/speecht5_hifigan",
        target_mels: int = 80,
        vocoder_override: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.target_mels = int(target_mels)

        if vocoder_override is not None:
            self.vocoder: nn.Module = vocoder_override
        else:
            from transformers import SpeechT5HifiGan

            self.vocoder = SpeechT5HifiGan.from_pretrained(model_name)

        self.eval()
        for param in self.vocoder.parameters():
            param.requires_grad = False

    def train(self, mode: bool = True) -> HiFiGANVocoder:
        super().train(False)
        return self

    @torch.no_grad()
    def mel_m11_to_waveform(self, mel_m11: torch.Tensor) -> torch.Tensor:
        """Convert normalized log-Mel ``[1, F, T]`` or ``[F, T]`` -> mono waveform ``[N]``."""
        from src.data.audio_dataset import denormalize_log_mel

        spec = mel_m11.detach().float()
        if spec.ndim == 3:
            spec = spec.squeeze(0)
        if spec.ndim != 2:
            raise ValueError(f"Expected 2D [F, T] or 3D [1, F, T] spectrogram, got {tuple(mel_m11.shape)}.")

        # Natural-log Mel -> base-10 log Mel expected by SpeechT5 HiFi-GAN
        log_mel_ln = denormalize_log_mel(spec)
        log_mel_10 = (log_mel_ln / math.log(10.0)).clamp(min=-6.0, max=2.5)

        if log_mel_10.shape[0] != self.target_mels:
            log_mel_10 = F.interpolate(
                log_mel_10.unsqueeze(0).unsqueeze(0),
                size=(self.target_mels, log_mel_10.shape[1]),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0).squeeze(0)

        first_param = next(self.vocoder.parameters(), None)
        device = first_param.device if first_param is not None else log_mel_10.device
        # SpeechT5HifiGan expects [B, T, 80]
        inp = log_mel_10.T.unsqueeze(0).to(device=device, dtype=torch.float32)
        wav = self.vocoder(inp).squeeze(0).float().cpu()
        peak = wav.abs().max().clamp(min=1e-6)
        return (wav / peak * 0.95).clamp(-1.0, 1.0)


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


class EnCodecLatentCodec(nn.Module):
    """Frozen pretrained 24 kHz continuous neural audio codec (``facebook/encodec_24khz``).

    Maps mono 24 kHz waveforms ``[B, 1, L]`` into continuous pre-quantization latents
    ``[B, 128, T]`` (75 Hz frame rate, 320x temporal compression) and decodes them
    back into crisp general-audio 24 kHz waveforms without Mel/phase mismatch.
    """

    def __init__(
        self,
        model_name: str = "facebook/encodec_24khz",
        codec_override: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        if codec_override is not None:
            self.codec: nn.Module = codec_override
        else:
            from transformers import EncodecModel

            self.codec = EncodecModel.from_pretrained(model_name)

        self.sample_rate = int(getattr(self.codec.config, "sampling_rate", 24000))  # type: ignore[union-attr]
        self.latent_dim = int(getattr(self.codec.config, "hidden_size", 128))  # type: ignore[union-attr]
        self.eval()
        for param in self.codec.parameters():
            param.requires_grad = False

    def train(self, mode: bool = True) -> EnCodecLatentCodec:
        super().train(False)
        return self

    def _device(self) -> torch.device:
        first_param = next(self.codec.parameters(), None)
        return first_param.device if first_param is not None else torch.device("cpu")

    @torch.no_grad()
    def encode_continuous(self, wav_24k: torch.Tensor) -> torch.Tensor:
        """Encode mono 24 kHz audio ``[B, 1, L]`` -> continuous latents ``[B, C, T]``."""
        if wav_24k.ndim == 2:
            wav_24k = wav_24k.unsqueeze(1)
        if wav_24k.ndim != 3:
            raise ValueError(f"Expected [B, 1, L] or [B, L] waveform, got {tuple(wav_24k.shape)}.")
        inp = wav_24k.to(device=self._device(), dtype=torch.float32)
        return self.codec.encoder(inp)  # type: ignore[operator]

    @torch.no_grad()
    def decode_continuous(
        self,
        z: torch.Tensor,
        *,
        peak_normalize: bool = True,
    ) -> torch.Tensor:
        """Decode continuous latents ``[B, C, T]`` -> mono 24 kHz audio ``[B, 1, L]``."""
        if z.ndim == 2:
            z = z.unsqueeze(0)
        if z.ndim != 3:
            raise ValueError(f"Expected [B, C, T] or [C, T] latents, got {tuple(z.shape)}.")
        inp = z.to(device=self._device(), dtype=torch.float32)
        wav = self.codec.decoder(inp).float()  # type: ignore[operator]
        if peak_normalize:
            peak = wav.abs().amax(dim=(1, 2), keepdim=True).clamp(min=1e-6)
            wav = (wav / peak * 0.95).clamp(-1.0, 1.0)
        else:
            wav = wav.clamp(-1.0, 1.0)
        return wav
