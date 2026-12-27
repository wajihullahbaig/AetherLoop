"""Phase 7.3: 3-Way Audio Codec/Vocoder Comparison on Real ESC-50.

Compares round-trip spectral reconstruction on real ESC-50 validation clips:
  1. **Griffin-Lim** (16 kHz classical zero-weight baseline)
  2. **SpeechT5 HiFi-GAN** (16 kHz speech-pretrained neural vocoder)
  3. **EnCodec Continuous** (24 kHz general-audio neural codec, ``facebook/encodec_24khz``)

Exports playable side-by-side WAVs under ``outputs/phase7_vocoder_compare/`` and
a clean comparison JPG to ``docs/figures/phase7_vocoder_comparison.jpg``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torchaudio.functional as AF  # noqa: E402
import torchaudio.transforms as T  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import ESC50SpectrogramDataset  # noqa: E402
from src.data.audio_dataset import _read_wav_mono, normalize_log_mel  # noqa: E402
from src.priors import compute_log_mel_l1, compute_spectral_convergence  # noqa: E402
from src.utils import (  # noqa: E402
    EnCodecLatentCodec,
    HiFiGANVocoder,
    mel_m11_to_waveform,
    resolve_device,
    save_waveform_wav,
)


def _wav_to_mel_m11(
    wav: torch.Tensor,
    sr: int = 16000,
    n_fft: int = 512,
    hop: int = 256,
    n_mels: int = 64,
    n_frames: int = 64,
) -> torch.Tensor:
    mel_tf = T.MelSpectrogram(sample_rate=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels)
    spec = mel_tf(wav.float().cpu().unsqueeze(0)).squeeze(0)
    if spec.shape[1] < n_frames:
        spec = torch.nn.functional.pad(spec, (0, n_frames - spec.shape[1]))
    else:
        spec = spec[:, :n_frames]
    return normalize_log_mel(torch.log(spec.clamp(min=1e-5)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="3-Way Vocoder/Codec Comparison on ESC-50.")
    parser.add_argument("--no-encodec", action="store_true")
    args = parser.parse_args(argv)
    include_encodec = not args.no_encodec

    device = resolve_device("auto")
    out_dir = REPO_ROOT / "outputs" / "phase7_vocoder_compare"
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = ESC50SpectrogramDataset(
        data_root="data", split="val", n_fft=512, hop_length=256, n_mels=64, n_frames=64, sample_rate=16000
    )
    hifi = HiFiGANVocoder().to(device)
    encodec = EnCodecLatentCodec().to(device) if include_encodec else None

    # Gather real val WAV paths matching ESC50SpectrogramDataset order
    esc_root = REPO_ROOT / "data" / "audio" / "esc50" / "ESC-50-master"
    val_wav_paths: list[Path] = []
    with (esc_root / "meta" / "esc50.csv").open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if int(row["fold"]) == 5:
                val_wav_paths.append(esc_root / "audio" / row["filename"])

    sample_ids = [0, 2, 5, 8]
    gl_sc, gl_l1, gl_ms = [], [], []
    hf_sc, hf_l1, hf_ms = [], [], []
    ec_sc, ec_l1, ec_ms = [], [], []
    examples = []

    for idx in sample_ids:
        item = ds[idx]
        mel_orig = item["mel"].squeeze(0)  # [64, 64]
        cls_id = int(item["label"].item())

        t0 = time.perf_counter()
        wav_gl = mel_m11_to_waveform(mel_orig, sample_rate=16000, n_fft=512, hop_length=256, n_mels=64)
        gl_ms.append((time.perf_counter() - t0) * 1000.0)
        save_waveform_wav(wav_gl, out_dir / f"esc50_idx{idx}_cls{cls_id}_griffin_lim.wav", sample_rate=16000)

        t0 = time.perf_counter()
        wav_hf = hifi.mel_m11_to_waveform(mel_orig)
        hf_ms.append((time.perf_counter() - t0) * 1000.0)
        save_waveform_wav(wav_hf, out_dir / f"esc50_idx{idx}_cls{cls_id}_hifigan.wav", sample_rate=16000)

        mel_gl = _wav_to_mel_m11(wav_gl)
        mel_hf = _wav_to_mel_m11(wav_hf)
        gl_sc.append(float(compute_spectral_convergence(mel_gl + 1.0, mel_orig + 1.0).item()))
        gl_l1.append(float(compute_log_mel_l1(mel_gl, mel_orig).item()))
        hf_sc.append(float(compute_spectral_convergence(mel_hf + 1.0, mel_orig + 1.0).item()))
        hf_l1.append(float(compute_log_mel_l1(mel_hf, mel_orig).item()))

        mel_ec = None
        wav_ec_16k = None
        if encodec is not None:
            raw_wav, sr = _read_wav_mono(val_wav_paths[idx])
            wav_24k = AF.resample(raw_wav.unsqueeze(0), orig_freq=sr, new_freq=24000).squeeze(0)[:24000]
            if wav_24k.numel() < 24000:
                wav_24k = torch.nn.functional.pad(wav_24k, (0, 24000 - wav_24k.numel()))
            peak = wav_24k.abs().max().clamp(min=1e-6)
            wav_24k = (wav_24k / peak * 0.90).clamp(-1.0, 1.0)
            wav_ref_16k = AF.resample(wav_24k.unsqueeze(0), orig_freq=24000, new_freq=16000).squeeze(0)
            mel_ref = _wav_to_mel_m11(wav_ref_16k)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            z_ec = encodec.encode_continuous(wav_24k.view(1, 1, -1))
            wav_ec_24k = encodec.decode_continuous(z_ec).squeeze(0).squeeze(0).cpu()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            ec_ms.append((time.perf_counter() - t0) * 1000.0)
            save_waveform_wav(wav_ec_24k, out_dir / f"esc50_idx{idx}_cls{cls_id}_encodec24k.wav", sample_rate=24000)

            wav_ec_16k = AF.resample(wav_ec_24k.unsqueeze(0), orig_freq=24000, new_freq=16000).squeeze(0)
            mel_ec = _wav_to_mel_m11(wav_ec_16k)
            ec_sc.append(float(compute_spectral_convergence(mel_ec + 1.0, mel_ref + 1.0).item()))
            ec_l1.append(float(compute_log_mel_l1(mel_ec, mel_ref).item()))

        examples.append((cls_id, mel_orig, mel_gl, mel_hf, mel_ec, wav_gl, wav_hf, wav_ec_16k))

    summary: dict[str, dict[str, float]] = {
        "griffin_lim": {
            "mean_sc": sum(gl_sc) / len(gl_sc),
            "mean_mel_l1": sum(gl_l1) / len(gl_l1),
            "mean_ms": sum(gl_ms) / len(gl_ms),
        },
        "hifigan_speecht5": {
            "mean_sc": sum(hf_sc) / len(hf_sc),
            "mean_mel_l1": sum(hf_l1) / len(hf_l1),
            "mean_ms": sum(hf_ms) / len(hf_ms),
        },
    }
    if encodec is not None:
        summary["encodec_24khz_cont"] = {
            "mean_sc": sum(ec_sc) / len(ec_sc),
            "mean_mel_l1": sum(ec_l1) / len(ec_l1),
            "mean_ms": sum(ec_ms) / len(ec_ms),
        }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    # Build clean comparison figure
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 6.2))
    fig.patch.set_facecolor("white")
    cls_id, mel_o, mel_g, mel_h, mel_e, wav_g, wav_h, wav_e = examples[0]
    spec_cols = [
        (f"Target ESC-50 Mel (cls_{cls_id})", mel_o),
        ("Griffin-Lim (16 kHz)", mel_g),
        ("SpeechT5 HiFi-GAN (16 kHz)", mel_h),
        ("EnCodec Cont. (24 kHz)" if mel_e is not None else "—", mel_e if mel_e is not None else mel_o),
    ]
    for col, (title, spec) in enumerate(spec_cols):
        ax = axes[0, col]
        ax.imshow(spec.numpy(), cmap="magma", origin="lower", aspect="auto")
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.axis("off")

    names = ["Griffin-Lim", "HiFi-GAN"] + (["EnCodec 24k"] if encodec is not None else [])
    colors = ["#94a3b8", "#7c3aed"] + (["#059669"] if encodec is not None else [])
    sc_vals = [summary["griffin_lim"]["mean_sc"], summary["hifigan_speecht5"]["mean_sc"]] + (
        [summary["encodec_24khz_cont"]["mean_sc"]] if encodec is not None else []
    )
    l1_vals = [summary["griffin_lim"]["mean_mel_l1"], summary["hifigan_speecht5"]["mean_mel_l1"]] + (
        [summary["encodec_24khz_cont"]["mean_mel_l1"]] if encodec is not None else []
    )
    ms_vals = [summary["griffin_lim"]["mean_ms"], summary["hifigan_speecht5"]["mean_ms"]] + (
        [summary["encodec_24khz_cont"]["mean_ms"]] if encodec is not None else []
    )

    axes[1, 0].plot((wav_e if wav_e is not None else wav_h).numpy()[:4000], color="#059669", lw=0.7)
    axes[1, 0].set_title("EnCodec Waveform (250ms)" if wav_e is not None else "HiFi-GAN Waveform", fontsize=9, fontweight="bold")
    axes[1, 0].set_ylim(-1.05, 1.05)
    axes[1, 0].grid(True, alpha=0.25)

    for ax, vals, title, fmt in [
        (axes[1, 1], sc_vals, "Round-Trip SC ↓", "{:.3f}"),
        (axes[1, 2], l1_vals, "Round-Trip Mel L1 ↓", "{:.3f}"),
        (axes[1, 3], ms_vals, "Latency / Clip (ms) ↓", "{:.1f}ms"),
    ]:
        ax.bar(names, vals, color=colors, width=0.55, edgecolor="#1e293b", lw=0.8)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_ylim(0, max(vals) * 1.30)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.tick_params(axis="x", labelsize=8)
        for i, v in enumerate(vals):
            ax.text(i, v + max(vals) * 0.03, fmt.format(v), ha="center", va="bottom", fontweight="bold", fontsize=8.3)

    fig.suptitle(
        "Phase 7.3 Audio Codec/Vocoder Comparison: Griffin-Lim vs. SpeechT5 HiFi-GAN vs. EnCodec 24 kHz (Real ESC-50)",
        fontsize=11.8,
        fontweight="bold",
        color="#0f172a",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig_path = REPO_ROOT / "docs" / "figures" / "phase7_vocoder_comparison.jpg"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, format="jpeg", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved comparison figure: {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
