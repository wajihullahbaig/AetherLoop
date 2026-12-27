"""Offline EnCodec 24 kHz Continuous Audio Latent Cache Builder for ESC-50.

Encodes real open-source ESC-50 audio clips (folds 1-4 = 1,600 train, fold 5 = 400 val)
into normalized continuous pre-quantization ``facebook/encodec_24khz`` latents
``[N, 128, 128]`` (75 Hz frame rate -> 40,960 samples = 1.707s per clip), selecting the
highest-energy window of each 5s recording so every latent frame carries real acoustic
content rather than leading/trailing silence.

Usage:
    python scripts/cache_audio_latents.py
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import torch
import torchaudio.functional as AF

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.audio_dataset import _read_wav_mono  # noqa: E402
from src.utils import EnCodecLatentCodec, resolve_device  # noqa: E402


def _select_loudest_window(wav: torch.Tensor, target_len: int) -> torch.Tensor:
    """Return a length-``target_len`` slice centered on the highest-energy region."""
    if wav.numel() <= target_len:
        if wav.numel() < target_len:
            return torch.nn.functional.pad(wav, (0, target_len - wav.numel()))
        return wav
    stride = max(1, target_len // 16)
    win = wav.unfold(0, target_len, stride)  # [num_win, target_len]
    energies = win.pow(2).mean(dim=1)
    best = int(energies.argmax().item())
    return win[best].contiguous()


def _load_esc50_split(
    esc_root: Path,
    split: str,
    target_sr: int,
    target_len: int,
) -> tuple[list[torch.Tensor], list[int], dict[int, str]]:
    meta_csv = esc_root / "meta" / "esc50.csv"
    audio_dir = esc_root / "audio"
    if not meta_csv.is_file():
        raise FileNotFoundError(f"ESC-50 metadata not found at {meta_csv}")

    wavs: list[torch.Tensor] = []
    labels: list[int] = []
    class_map: dict[int, str] = {}

    with meta_csv.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            fold = int(row["fold"])
            target = int(row["target"])
            class_map[target] = row["category"]
            is_val = fold == 5
            if (split == "val" and not is_val) or (split == "train" and is_val):
                continue
            wav, sr = _read_wav_mono(audio_dir / row["filename"])
            if sr != target_sr:
                wav = AF.resample(wav.unsqueeze(0), orig_freq=sr, new_freq=target_sr).squeeze(0)
            wav = _select_loudest_window(wav, target_len)
            peak = wav.abs().max().clamp(min=1e-6)
            wav = (wav / peak * 0.90).clamp(-1.0, 1.0)
            wavs.append(wav)
            labels.append(target)

    return wavs, labels, class_map


@torch.no_grad()
def _encode_all(
    codec: EnCodecLatentCodec,
    wavs: list[torch.Tensor],
    batch_size: int = 32,
) -> torch.Tensor:
    chunks: list[torch.Tensor] = []
    for i in range(0, len(wavs), batch_size):
        batch = torch.stack(wavs[i : i + batch_size], dim=0).unsqueeze(1)  # [B, 1, L]
        z = codec.encode_continuous(batch)  # [B, 128, 128]
        chunks.append(z.float().cpu())
    return torch.cat(chunks, dim=0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-cache ESC-50 EnCodec 24 kHz continuous latents.")
    parser.add_argument("--codec-model", type=str, default="facebook/encodec_24khz")
    parser.add_argument("--num-frames", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = resolve_device("auto")
    esc_root = REPO_ROOT / "data" / "audio" / "esc50" / "ESC-50-master"
    target_sr = 24000
    target_len = int(args.num_frames) * 320  # EnCodec 24kHz hop = 320 samples (75 Hz)

    print(f"Loading frozen EnCodec: {args.codec_model} on {device} ...")
    codec = EnCodecLatentCodec(model_name=args.codec_model).to(device)

    print(f"Reading & resampling ESC-50 (target_sr={target_sr}, target_len={target_len} = {target_len / target_sr:.2f}s) ...")
    tr_wavs, tr_labels, cls_map = _load_esc50_split(esc_root, "train", target_sr, target_len)
    va_wavs, va_labels, _ = _load_esc50_split(esc_root, "val", target_sr, target_len)
    class_names = [cls_map[i] for i in sorted(cls_map)]

    print(f"Encoding {len(tr_wavs)} train + {len(va_wavs)} val clips ...")
    z_tr = _encode_all(codec, tr_wavs, batch_size=args.batch_size)
    z_va = _encode_all(codec, va_wavs, batch_size=args.batch_size)

    # Global train normalization so latent Flow-Matching sees unit variance
    mean = float(z_tr.mean().item())
    std = float(z_tr.std().clamp(min=1e-6).item())
    z_tr_norm = ((z_tr - mean) / std).half()
    z_va_norm = ((z_va - mean) / std).half()

    out_dir = REPO_ROOT / "data" / "latents"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "esc50_encodec24k.pt"
    payload = {
        "dataset": "esc50",
        "codec_model": args.codec_model,
        "sample_rate": target_sr,
        "num_frames": int(args.num_frames),
        "latent_dim": int(z_tr.shape[1]),
        "num_classes": len(class_names),
        "class_names": class_names,
        "latent_mean": mean,
        "latent_std": std,
        "train_latents": z_tr_norm,
        "train_labels": torch.tensor(tr_labels, dtype=torch.long),
        "val_latents": z_va_norm,
        "val_labels": torch.tensor(va_labels, dtype=torch.long),
    }
    torch.save(payload, out_path)
    mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Saved {out_path} ({mb:.1f} MB) in {time.perf_counter() - t0:.1f}s | "
        f"train={tuple(z_tr_norm.shape)} val={tuple(z_va_norm.shape)} | "
        f"raw_mean={mean:.4f} raw_std={std:.4f} | "
        f"norm_range=[{z_tr_norm.float().min():.2f}, {z_tr_norm.float().max():.2f}]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
