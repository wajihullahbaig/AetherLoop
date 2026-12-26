"""Phase 7.2: Compare Griffin-Lim vs. Pretrained Neural HiFi-GAN Vocoder on Real ESC-50.

Evaluates round-trip spectral reconstruction (real ESC-50 log-Mel -> vocoder WAV ->
re-computed log-Mel) on real audio clips, saves playable side-by-side WAVs under
``outputs/phase7_vocoder_compare/``, and exports a comparison figure to
``docs/figures/phase7_vocoder_comparison.jpg``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torchaudio.transforms as T  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import ESC50SpectrogramDataset  # noqa: E402
from src.data.audio_dataset import normalize_log_mel  # noqa: E402
from src.priors import compute_log_mel_l1, compute_spectral_convergence  # noqa: E402
from src.utils import HiFiGANVocoder, mel_m11_to_waveform, resolve_device, save_waveform_wav  # noqa: E402


def _wav_to_mel_m11(wav: torch.Tensor, sr: int = 16000, n_fft: int = 512, hop: int = 256, n_mels: int = 64, n_frames: int = 64) -> torch.Tensor:
    mel_tf = T.MelSpectrogram(sample_rate=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels)
    spec = mel_tf(wav.float().cpu().unsqueeze(0)).squeeze(0)  # [F, T]
    if spec.shape[1] < n_frames:
        spec = torch.nn.functional.pad(spec, (0, n_frames - spec.shape[1]))
    else:
        spec = spec[:, :n_frames]
    log_mel = torch.log(spec.clamp(min=1e-5))
    return normalize_log_mel(log_mel)


def main() -> int:
    device = resolve_device("auto")
    out_dir = REPO_ROOT / "outputs" / "phase7_vocoder_compare"
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = ESC50SpectrogramDataset(data_root="data", split="val", n_fft=512, hop_length=256, n_mels=64, n_frames=64, sample_rate=16000)
    hifi = HiFiGANVocoder().to(device)

    sample_ids = [0, 2, 5, 8]
    gl_sc, gl_l1, hf_sc, hf_l1 = [], [], [], []
    gl_ms, hf_ms = [], []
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
        examples.append((cls_id, mel_orig, mel_gl, mel_hf, wav_gl, wav_hf))

    summary = {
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
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    # Build clean side-by-side comparison figure
    fig, axes = plt.subplots(2, 4, figsize=(14.5, 6.0))
    fig.patch.set_facecolor("white")
    cls_id, mel_o, mel_g, mel_h, wav_g, wav_h = examples[0]
    for col, (title, spec) in enumerate([
        (f"Target ESC-50 Mel (cls_{cls_id})", mel_o),
        ("Griffin-Lim Round-Trip Mel", mel_g),
        ("HiFi-GAN Round-Trip Mel", mel_h),
    ]):
        ax = axes[0, col]
        ax.imshow(spec.numpy(), cmap="magma", origin="lower", aspect="auto")
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.axis("off")

    # Summary bar chart in top-right
    ax_b = axes[0, 3]
    names = ["Griffin-Lim", "HiFi-GAN"]
    ax_b.bar(names, [summary["griffin_lim"]["mean_sc"], summary["hifigan_speecht5"]["mean_sc"]],
             color=["#94a3b8", "#7c3aed"], width=0.52, edgecolor="#1e293b", lw=0.8)
    ax_b.set_title("Round-Trip SC ↓", fontsize=9.5, fontweight="bold")
    sc_vals = [summary["griffin_lim"]["mean_sc"], summary["hifigan_speecht5"]["mean_sc"]]
    ax_b.set_ylim(0, max(sc_vals) * 1.28)
    ax_b.grid(True, axis="y", linestyle="--", alpha=0.35)
    for i, v in enumerate(sc_vals):
        ax_b.text(i, v + max(sc_vals) * 0.03, f"{v:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=8.8)

    # Bottom row: waveforms + latency comparison
    ax_wg = axes[1, 0]
    ax_wg.plot(wav_g.numpy()[:4000], color="#475569", lw=0.7)
    ax_wg.set_title("Griffin-Lim Waveform (first 250ms)", fontsize=9, fontweight="bold")
    ax_wg.set_ylim(-1.05, 1.05)
    ax_wg.grid(True, alpha=0.25)

    ax_wh = axes[1, 1]
    ax_wh.plot(wav_h.numpy()[:4000], color="#7c3aed", lw=0.7)
    ax_wh.set_title("HiFi-GAN Waveform (first 250ms)", fontsize=9, fontweight="bold")
    ax_wh.set_ylim(-1.05, 1.05)
    ax_wh.grid(True, alpha=0.25)

    ax_l1 = axes[1, 2]
    ax_l1.bar(names, [summary["griffin_lim"]["mean_mel_l1"], summary["hifigan_speecht5"]["mean_mel_l1"]],
              color=["#94a3b8", "#7c3aed"], width=0.52, edgecolor="#1e293b", lw=0.8)
    ax_l1.set_title("Round-Trip Mel L1 ↓", fontsize=9.5, fontweight="bold")
    l1_vals = [summary["griffin_lim"]["mean_mel_l1"], summary["hifigan_speecht5"]["mean_mel_l1"]]
    ax_l1.set_ylim(0, max(l1_vals) * 1.28)
    ax_l1.grid(True, axis="y", linestyle="--", alpha=0.35)
    for i, v in enumerate(l1_vals):
        ax_l1.text(i, v + max(l1_vals) * 0.03, f"{v:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=8.8)

    ax_ms = axes[1, 3]
    ms_vals = [summary["griffin_lim"]["mean_ms"], summary["hifigan_speecht5"]["mean_ms"]]
    ax_ms.bar(names, ms_vals,
              color=["#94a3b8", "#16a34a"], width=0.52, edgecolor="#1e293b", lw=0.8)
    ax_ms.set_title("Vocoder Latency / Clip (ms) ↓", fontsize=9.5, fontweight="bold")
    ax_ms.set_ylim(0, max(ms_vals) * 1.28)
    ax_ms.grid(True, axis="y", linestyle="--", alpha=0.35)
    for i, v in enumerate(ms_vals):
        ax_ms.text(i, v + max(ms_vals) * 0.03, f"{v:.1f}ms", ha="center", va="bottom", fontweight="bold", fontsize=8.8)

    fig.suptitle("Phase 7.2 Vocoder Evaluation: Classical Griffin-Lim vs. Neural SpeechT5 HiFi-GAN (Real ESC-50)",
                 fontsize=12.0, fontweight="bold", color="#0f172a")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig_path = REPO_ROOT / "docs" / "figures" / "phase7_vocoder_comparison.jpg"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, format="jpeg", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved comparison figure: {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
