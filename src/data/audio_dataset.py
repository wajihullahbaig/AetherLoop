"""Phase 4: Audio spectrogram datasets (procedural tonal/percussive loops + open-source ESC-50)."""

from __future__ import annotations

import csv
import math
import wave
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.priors import MelFilterbank, STFTTransform

SYNTHETIC_AUDIO_CLASSES: tuple[str, ...] = (
    "sine_chord",
    "chirp_up",
    "chirp_down",
    "kick_pulse",
    "hihat_burst",
    "arpeggio",
    "vibrato_pad",
    "drum_groove",
)

# Log-Mel normalization range mapping roughly [-11.5, 2.5] -> [-1, 1]
_LOG_MEL_MIN: float = -11.5
_LOG_MEL_MAX: float = 2.5


def normalize_log_mel(log_mel: torch.Tensor) -> torch.Tensor:
    """Normalize log-Mel spectrogram into ``[-1, 1]`` for Flow-Matching."""
    norm = 2.0 * (log_mel - _LOG_MEL_MIN) / (_LOG_MEL_MAX - _LOG_MEL_MIN) - 1.0
    return norm.clamp(-1.0, 1.0)


def denormalize_log_mel(mel_m11: torch.Tensor) -> torch.Tensor:
    """Map normalized ``[-1, 1]`` spectrogram back to approximate log-Mel scale."""
    return 0.5 * (mel_m11 + 1.0) * (_LOG_MEL_MAX - _LOG_MEL_MIN) + _LOG_MEL_MIN


def _synthesize_waveform(
    class_id: int,
    sample_rate: int,
    num_samples: int,
    rng: torch.Generator,
) -> torch.Tensor:
    """Synthesize a clean 1D waveform ``[num_samples]`` in ``[-1, 1]`` for 8 distinct audio classes."""
    t = torch.linspace(0.0, float(num_samples) / float(sample_rate), steps=num_samples)
    f0 = float(torch.empty(1).uniform_(180.0, 440.0, generator=rng).item())

    if class_id == 0:  # sine_chord (harmonic triad)
        wav = (
            0.45 * torch.sin(2.0 * math.pi * f0 * t)
            + 0.30 * torch.sin(2.0 * math.pi * (1.25 * f0) * t)
            + 0.25 * torch.sin(2.0 * math.pi * (1.5 * f0) * t)
        )
    elif class_id == 1:  # chirp_up
        f1 = f0 * 3.5
        phase = 2.0 * math.pi * (f0 * t + 0.5 * (f1 - f0) * t * t)
        wav = 0.85 * torch.sin(phase)
    elif class_id == 2:  # chirp_down
        f1 = f0 * 3.5
        phase = 2.0 * math.pi * (f1 * t - 0.5 * (f1 - f0) * t * t)
        wav = 0.85 * torch.sin(phase)
    elif class_id == 3:  # kick_pulse (4 percussive low-end thumps)
        wav = torch.zeros_like(t)
        for beat in range(4):
            t_rel = (t - beat * 0.25).clamp(min=0.0)
            active = (t >= beat * 0.25).float()
            env = torch.exp(-18.0 * t_rel) * active
            freq_env = 55.0 + 140.0 * torch.exp(-25.0 * t_rel)
            wav = wav + 0.9 * env * torch.sin(2.0 * math.pi * freq_env * t_rel)
    elif class_id == 4:  # hihat_burst (percussive broadband clicks)
        wav = torch.zeros_like(t)
        noise = torch.randn(num_samples, generator=rng)
        for beat in range(8):
            t_rel = (t - beat * 0.125).clamp(min=0.0)
            active = (t >= beat * 0.125).float()
            env = torch.exp(-45.0 * t_rel) * active
            wav = wav + 0.7 * env * noise
    elif class_id == 5:  # arpeggio (4 stepped harmonic notes)
        ratios = (1.0, 1.25, 1.5, 2.0)
        wav = torch.zeros_like(t)
        for idx, ratio in enumerate(ratios):
            mask = ((t >= idx * 0.25) & (t < (idx + 1) * 0.25)).float()
            t_rel = (t - idx * 0.25).clamp(min=0.0)
            env = torch.exp(-6.0 * t_rel) * mask
            wav = wav + 0.8 * env * torch.sin(2.0 * math.pi * (f0 * ratio) * t)
    elif class_id == 6:  # vibrato_pad
        vib = 15.0 * torch.sin(2.0 * math.pi * 6.0 * t)
        wav = 0.7 * torch.sin(2.0 * math.pi * f0 * t + vib * 0.15) + 0.25 * torch.sin(
            4.0 * math.pi * f0 * t
        )
    else:  # drum_groove (mixed harmonic bass + percussive clicks)
        bass = 0.45 * torch.sin(2.0 * math.pi * (f0 * 0.5) * t)
        noise = torch.randn(num_samples, generator=rng)
        clicks = torch.zeros_like(t)
        for beat in range(4):
            t_rel = (t - beat * 0.25).clamp(min=0.0)
            active = (t >= beat * 0.25).float()
            clicks = clicks + 0.65 * torch.exp(-35.0 * t_rel) * active * noise
        wav = bass + clicks

    wav = wav + 0.015 * torch.randn(num_samples, generator=rng)
    peak = wav.abs().max().clamp(min=1e-6)
    return (wav / peak * 0.9).clamp(-1.0, 1.0)


class SyntheticAudioSpectrogramDataset(Dataset[dict[str, torch.Tensor]]):
    """Compact 8-class harmonic/percussive log-Mel spectrogram dataset for Phase 4."""

    def __init__(
        self,
        num_samples: int = 2000,
        sample_rate: int = 16000,
        duration_seconds: float = 1.0,
        n_fft: int = 512,
        hop_length: int = 256,
        n_mels: int = 64,
        n_frames: int = 64,
        seed: int = 42,
        cache_in_memory: bool = False,
    ) -> None:
        self.num_samples = int(num_samples)
        self.sample_rate = int(sample_rate)
        self.wav_length = int(round(sample_rate * duration_seconds))
        self.n_mels = int(n_mels)
        self.n_frames = int(n_frames)
        self.seed = int(seed)
        self.num_classes = len(SYNTHETIC_AUDIO_CLASSES)

        self._stft = STFTTransform(n_fft=n_fft, hop_length=hop_length)
        self._mel = MelFilterbank(
            sample_rate=sample_rate, n_fft=n_fft, n_mels=n_mels, log_compress=True
        )
        self._cache: list[dict[str, torch.Tensor]] | None = None
        if cache_in_memory:
            self._cache = [self._generate_item(idx) for idx in range(self.num_samples)]

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        split: Literal["train", "val"] = "train",
    ) -> SyntheticAudioSpectrogramDataset:
        a_cfg = config.get("audio", {})
        d_cfg = config.get("dataset", {})
        base_seed = int(config.get("reproducibility", {}).get("seed", 42))
        split_seed = base_seed if split == "train" else base_seed + 100_000
        num_samples = int(
            d_cfg.get("train_samples", 2000)
            if split == "train"
            else d_cfg.get("val_samples", 320)
        )
        return cls(
            num_samples=num_samples,
            sample_rate=int(a_cfg.get("sample_rate", 16000)),
            duration_seconds=float(a_cfg.get("duration_seconds", 1.0)),
            n_fft=int(a_cfg.get("n_fft", 512)),
            hop_length=int(a_cfg.get("hop_length", 256)),
            n_mels=int(a_cfg.get("n_mels", 64)),
            n_frames=int(a_cfg.get("n_frames", 64)),
            seed=split_seed,
            cache_in_memory=bool(d_cfg.get("cache_in_memory", False)),
        )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if index < 0 or index >= self.num_samples:
            raise IndexError(f"Index {index} out of range for dataset of size {self.num_samples}.")
        if self._cache is not None:
            return self._cache[index]
        return self._generate_item(index)

    def _generate_item(self, index: int) -> dict[str, torch.Tensor]:
        rng = torch.Generator()
        rng.manual_seed(self.seed + index * 10037)
        class_id = index % self.num_classes
        wav = _synthesize_waveform(class_id, self.sample_rate, self.wav_length, rng)

        with torch.no_grad():
            stft_out = self._stft(wav.unsqueeze(0))
            log_mel = self._mel(stft_out.magnitude).unsqueeze(1)  # [1, 1, F, T]
            resized = F.interpolate(
                log_mel,
                size=(self.n_mels, self.n_frames),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)  # [1, n_mels, n_frames]

        return {
            "mel": normalize_log_mel(resized),
            "label": torch.tensor(class_id, dtype=torch.long),
        }


def _read_wav_mono(path: Path) -> tuple[torch.Tensor, int]:
    """Read a PCM WAV file using Python's stdlib ``wave`` module -> ``[T]`` in ``[-1, 1]``."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0

    if n_channels > 1:
        arr = arr.reshape(-1, n_channels).mean(axis=1)
    return torch.from_numpy(arr.copy()), sr


class ESC50SpectrogramDataset(Dataset[dict[str, torch.Tensor]]):
    """Open-source ESC-50 environmental sound spectrogram loader (``data/audio/esc50/``)."""

    def __init__(
        self,
        data_root: str | Path = "data",
        split: Literal["train", "val"] = "train",
        n_fft: int = 512,
        hop_length: int = 256,
        n_mels: int = 64,
        n_frames: int = 64,
        sample_rate: int = 16000,
    ) -> None:
        esc_root = Path(data_root) / "audio" / "esc50" / "ESC-50-master"
        meta_csv = esc_root / "meta" / "esc50.csv"
        audio_dir = esc_root / "audio"
        if not meta_csv.is_file():
            raise FileNotFoundError(
                f"ESC-50 not found at {esc_root}. "
                "Download it first with: python scripts/download_data.py --dataset esc50"
            )

        self.entries: list[tuple[Path, int]] = []
        with meta_csv.open("r", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                fold = int(row["fold"])
                is_val = fold == 5
                if (split == "val" and is_val) or (split == "train" and not is_val):
                    self.entries.append((audio_dir / row["filename"], int(row["target"])))

        self.n_mels = int(n_mels)
        self.n_frames = int(n_frames)
        self.num_classes = 50
        self._stft = STFTTransform(n_fft=n_fft, hop_length=hop_length)
        self._mel = MelFilterbank(
            sample_rate=sample_rate, n_fft=n_fft, n_mels=n_mels, log_compress=True
        )

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        wav_path, target = self.entries[index]
        wav, _ = _read_wav_mono(wav_path)
        with torch.no_grad():
            stft_out = self._stft(wav.unsqueeze(0))
            log_mel = self._mel(stft_out.magnitude).unsqueeze(1)
            resized = F.interpolate(
                log_mel,
                size=(self.n_mels, self.n_frames),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
        return {
            "mel": normalize_log_mel(resized),
            "label": torch.tensor(target, dtype=torch.long),
        }
