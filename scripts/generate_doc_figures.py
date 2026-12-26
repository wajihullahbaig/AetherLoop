"""Generate clean, publication-grade documentation figures under ``docs/figures/``.

Reads logged results directly from ``outputs/`` (git-ignored) and emits
committed, documentation-ready high-DPI JPG figures:
  1. ``docs/figures/architecture_overview.jpg`` — Unified Prelude-Core(xT)-Coda diagram
  2. ``docs/figures/phase1_to_4_benchmarks.jpg``  — 2x2 Phase 1–4 benchmark summary
  3. ``docs/figures/cross_modal_summary.jpg``     — Phase 5.1 synthesis dashboard copy
  4. ``docs/figures/scene_to_audio_storyboard.jpg`` — Phase 5.2 Visual-Scene-to-Audio demo
  5. ``docs/figures/unified_aetherloop_samples.jpg`` — Phase 6 4-task output panel
  6. ``docs/figures/unified_training_curves.jpg`` — Phase 6 loss curves

Usage:
    python scripts/generate_doc_figures.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DOCS_FIG_DIR = REPO_ROOT / "docs" / "figures"
OUTPUTS_DIR = REPO_ROOT / "outputs"


def _latest_file(pattern: str) -> Path | None:
    matches = sorted(OUTPUTS_DIR.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0] if matches else None


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    facecolor: str,
    edgecolor: str,
    fontsize: float = 8.5,
    bold: bool = False,
    text_color: str = "#1a1a2e",
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.6,
        edgecolor=edgecolor,
        facecolor=facecolor,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0,
        y + h / 2.0,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=text_color,
        zorder=4,
    )


def _draw_arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = "#3d405b",
    lw: float = 1.6,
    rad: float = 0.0,
    style: str = "-|>",
) -> None:
    arrow = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle=style,
        mutation_scale=13,
        linewidth=lw,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=2,
    )
    ax.add_patch(arrow)


def build_architecture_overview(out_path: Path, dpi: int = 180) -> Path:
    """Render a crisp schematic of Project AetherLoop's unified recurrent-depth engine."""
    fig, ax = plt.subplots(figsize=(13.5, 6.6))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Background column bands
    ax.add_patch(mpatches.Rectangle((0.02, 0.14), 0.25, 0.72, facecolor="#f4f7fb", edgecolor="#dce3ee", lw=1.2, zorder=0))
    ax.add_patch(mpatches.Rectangle((0.31, 0.14), 0.38, 0.72, facecolor="#fff8ef", edgecolor="#efd7b8", lw=1.5, zorder=0))
    ax.add_patch(mpatches.Rectangle((0.73, 0.14), 0.25, 0.72, facecolor="#f3faf5", edgecolor="#cde6d5", lw=1.2, zorder=0))

    ax.text(0.145, 0.895, "1. Modality Preludes (8.2% params)", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#22457a")
    ax.text(0.50, 0.895, "2. Single Shared LoopedBlock (91.8% params)", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#9c5600")
    ax.text(0.855, 0.895, "3. Lightweight Codas & Outputs", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1c6640")

    modalities = [
        (0.70, "Image Cls (CIFAR-10)\nPatchEmbed + [CLS]", "Cls Coda ->\n10-Class Logits", "#1f77b4", "#e8f1fb"),
        (0.52, "Image Gen (CIFAR-10)\nPatchEmbed + (t, y)", "Unpatchify Coda ->\nRGB Velocity v(x,t)", "#2ca02c", "#e9f7ed"),
        (0.34, "Audio Gen (Mel)\nPatchEmbed + (t, y)", "Unpatchify Coda ->\nMel Velocity v(S,t)", "#9467bd", "#f3edf9"),
        (0.16, "Text Gen (Shakespeare)\nToken + Pos Embed", "Vocab Coda ->\nCausal Next-Token", "#d62728", "#fcecec"),
    ]

    # Arrows from preludes -> central shared core (clean fanned left edge)
    for y, pre_txt, coda_txt, ec, fc in modalities:
        _draw_box(ax, 0.04, y, 0.21, 0.125, pre_txt, facecolor=fc, edgecolor=ec, fontsize=8.5, bold=True)
        _draw_box(ax, 0.75, y, 0.21, 0.125, coda_txt, facecolor=fc, edgecolor=ec, fontsize=8.5, bold=True)
        _draw_arrow(ax, 0.25, y + 0.0625, 0.34, 0.46, color=ec, lw=1.55)
        _draw_arrow(ax, 0.66, 0.46, 0.75, y + 0.0625, color=ec, lw=1.55)

    # Central Shared Engine (compact vertical stack with space for loop label)
    _draw_box(
        ax, 0.34, 0.56, 0.32, 0.11,
        "InputInjector\n(Anchor + h_{t-1})",
        facecolor="#ffe8cc", edgecolor="#d97706", fontsize=9.0, bold=True,
    )
    _draw_box(
        ax, 0.34, 0.40, 0.32, 0.12,
        "Shared UnifiedLoopedCore\n(AdaLN Transformer × core_depth)\nWeight-Tied across t = 1 ... T",
        facecolor="#ffd099", edgecolor="#b45309", fontsize=9.0, bold=True,
    )
    _draw_box(
        ax, 0.34, 0.24, 0.32, 0.11,
        "GatedResidualUpdate\nh_t = h_{t-1} + σ(g) · Δ_t",
        facecolor="#ffe8cc", edgecolor="#d97706", fontsize=9.0, bold=True,
    )

    _draw_arrow(ax, 0.50, 0.56, 0.50, 0.52, color="#9a3412", lw=1.8)
    _draw_arrow(ax, 0.50, 0.40, 0.50, 0.35, color="#9a3412", lw=1.8)
    # Clean top-loop feedback arrow inside the orange band (zero overlap with outputs)
    _draw_arrow(ax, 0.59, 0.24, 0.59, 0.175, color="#b45309", lw=1.6, style="-")
    _draw_arrow(ax, 0.59, 0.175, 0.41, 0.175, color="#b45309", lw=1.6, style="-")
    _draw_arrow(ax, 0.34, 0.68, 0.66, 0.68, color="#b45309", lw=1.9, style="<|-", rad=-0.28)
    ax.text(
        0.50, 0.745,
        "Recurrent Loop: repeat T passes",
        ha="center", va="center", fontsize=8.4, fontweight="bold", color="#9a3412",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#fff8ef", "edgecolor": "#d97706", "lw": 1.0},
        zorder=5,
    )

    # Classical priors bar (bottom left) -> cleanly up left side of orange band to InputInjector
    _draw_box(
        ax, 0.04, 0.03, 0.41, 0.08,
        "Frozen Classical Anchors (0 trainable params)\nVision: Sobel / Hessian / Laplacian   |   Audio: HPSS Envelopes",
        facecolor="#e6f4fa", edgecolor="#0284c7", fontsize=8.2, bold=True,
    )
    _draw_arrow(ax, 0.32, 0.11, 0.32, 0.615, color="#0284c7", lw=1.5, style="-")
    _draw_arrow(ax, 0.32, 0.615, 0.34, 0.615, color="#0284c7", lw=1.5, style="-|>")

    # Deep supervision bar (bottom right) -> cleanly from bottom of GatedResidualUpdate
    _draw_box(
        ax, 0.50, 0.03, 0.46, 0.08,
        "Deep Supervision Across All Depths (Training Only)\nL_total = Σ_{t=1..T} w_t · L_t   (exponential decay, zero inference overhead)",
        facecolor="#fef3c7", edgecolor="#ca8a04", fontsize=8.2, bold=True,
    )
    _draw_arrow(ax, 0.59, 0.175, 0.66, 0.11, color="#ca8a04", lw=1.5, style="-|>")

    ax.text(
        0.50, 0.96,
        "Project AetherLoop — Unified Recurrent-Depth Architecture (2.72M Total Params)",
        ha="center", va="center", fontsize=13.5, fontweight="bold", color="#0f172a",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="jpeg", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def build_phase1_to_4_benchmarks(out_path: Path, dpi: int = 180) -> Path:
    """Create a crisp 2x2 benchmark summary figure using logged Phases 1–4 results."""
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))
    fig.patch.set_facecolor("white")

    # Panel A: Phase 1 Vision IGSL (T=1 vs T=4)
    ax = axes[0, 0]
    labels = ["Synth T=1\n(163K)", "Synth T=4\n(163K)", "CIFAR-10 T=1\n(163K)", "CIFAR-10 T=4\n(163K)"]
    epes = [0.0584, 0.0482, 0.0505, 0.0499]
    ious = [0.8185, 0.8344, 0.9923, 0.9902]
    x = list(range(len(labels)))
    colors = ["#93c5fd", "#1d4ed8", "#86efac", "#15803d"]
    bars = ax.bar(x, epes, color=colors, width=0.58, edgecolor="#1e293b", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Validation EPE (lower is better)", fontweight="bold")
    ax.set_title("Phase 1: Vision IGSL Dewarping (T=1 vs T=4)", fontweight="bold", pad=8)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.set_ylim(0, 0.075)
    for bar, epe, iou in zip(bars, epes, ious):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.0015,
            f"EPE {epe:.4f}\nIoU {iou:.3f}",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold",
        )

    # Panel B: Phase 2 Dual-Space OCR vs AR Baseline
    ax = axes[0, 1]
    metrics_lbl = ["Best Val CER", "Final Val CER", "Final Val WER"]
    dual_vals = [0.7890, 0.7964, 1.0000]
    ar_vals = [0.8445, 1.0169, 1.2817]
    x2 = [0, 1, 2]
    w = 0.34
    b1 = ax.bar([i - w / 2 for i in x2], dual_vals, width=w, color="#f59e0b", edgecolor="#1e293b", lw=0.7, label="Dual-Space Looped (1.60M)")
    b2 = ax.bar([i + w / 2 for i in x2], ar_vals, width=w, color="#64748b", edgecolor="#1e293b", lw=0.7, label="AR Baseline (1.95M)")
    ax.set_xticks(x2)
    ax.set_xticklabels(metrics_lbl, fontsize=8.8)
    ax.set_ylabel("Error Rate (lower is better)", fontweight="bold")
    ax.set_title("Phase 2: Dual-Space OCR vs. AR Baseline", fontweight="bold", pad=8)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.set_ylim(0, 1.50)
    ax.legend(fontsize=8, loc="upper left")
    for b in list(b1) + list(b2):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            b.get_height() + 0.025,
            f"{b.get_height():.2f}",
            ha="center", va="bottom", fontsize=7.8,
        )

    # Panel C: Phase 3 ImageLoop-DiT Matched-FLOPs (S*T = 40)
    ax = axes[1, 0]
    cfgs = ["S=40, T=1", "S=20, T=2", "S=10, T=4"]
    fid3 = [0.12, 0.12, 0.17]
    lat3 = [1175.7, 1164.9, 1077.4]
    x3 = [0, 1, 2]
    bars3 = ax.bar(x3, fid3, color=["#6ee7b7", "#10b981", "#047857"], width=0.52, edgecolor="#1e293b", lw=0.7)
    ax.set_xticks(x3)
    ax.set_xticklabels(cfgs, fontsize=9)
    ax.set_ylabel("Proxy FID (lower is better)", fontweight="bold")
    ax.set_title("Phase 3: ImageLoop-DiT CIFAR-10 (S×T = 40)", fontweight="bold", pad=8)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.set_ylim(0, 0.24)
    for bar, fval, lval in zip(bars3, fid3, lat3):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.005,
            f"FID {fval:.2f}\n{lval:.0f} ms",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold",
        )

    # Panel D: Phase 4 AudioLoop-DiT Matched-FLOPs (S*T = 40)
    ax = axes[1, 1]
    fad4 = [0.42, 0.28, 0.25]
    lat4 = [1812.1, 1577.7, 1465.6]
    bars4 = ax.bar(x3, fad4, color=["#d8b4fe", "#a855f7", "#6b21a8"], width=0.52, edgecolor="#1e293b", lw=0.7)
    ax.set_xticks(x3)
    ax.set_xticklabels(cfgs, fontsize=9)
    ax.set_ylabel("Proxy FAD (lower is better)", fontweight="bold")
    ax.set_title("Phase 4: AudioLoop-DiT + HPSS (S×T = 40)", fontweight="bold", pad=8)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.set_ylim(0, 0.54)
    for bar, fval, lval in zip(bars4, fad4, lat4):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.012,
            f"FAD {fval:.2f}\n{lval:.0f} ms",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold",
        )

    fig.suptitle(
        "Project AetherLoop — Phases 1–4 Quantitative Benchmarks (Single GPU, bfloat16)",
        fontsize=13.5, fontweight="bold", color="#0f172a",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="jpeg", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def main() -> int:
    DOCS_FIG_DIR.mkdir(parents=True, exist_ok=True)

    generated: list[Path] = []
    generated.append(build_architecture_overview(DOCS_FIG_DIR / "architecture_overview.jpg"))
    generated.append(build_phase1_to_4_benchmarks(DOCS_FIG_DIR / "phase1_to_4_benchmarks.jpg"))

    copy_map = {
        "phase5_synthesis/cross_modal_summary.jpg": "cross_modal_summary.jpg",
        "phase5_capstone/*/plots/scene_to_audio_storyboard.jpg": "scene_to_audio_storyboard.jpg",
        "phase5_capstone/*/plots/audio_loop_refinement.jpg": "audio_loop_refinement.jpg",
        "phase3_image_loop_dit_deep/*/plots/samples/epoch_*.jpg": "phase3_deep_cifar10_samples.jpg",
        "phase3_image_loop_dit_deep/*/plots/flops_matched_benchmark.jpg": "phase3_deep_flops_benchmark.jpg",
        "phase3_looped_unet_fm/*/plots/samples/epoch_*.jpg": "phase3_looped_unet_samples.jpg",
        "phase3_looped_unet_fm/*/plots/loss_curves.jpg": "phase3_looped_unet_loss.jpg",
        "phase3_iterative_unet_fm/*/plots/samples/epoch_*.jpg": "phase3_iterative_unet_samples.jpg",
        "phase3_iterative_unet_fm/*/plots/per_loop_loss.jpg": "phase3_iterative_unet_per_loop.jpg",
        "phase3e_flowers102/*norepa*/plots/samples/epoch_010.jpg": "phase3e_flowers64_norepa_samples.jpg",
        "phase3e_flowers102/*_repa_*/plots/samples/epoch_010.jpg": "phase3e_flowers64_repa_samples.jpg",
        "phase3f_latent_flowers128/*/plots/samples/epoch_080.jpg": "phase3f_latent_flowers128_samples.jpg",
        "phase3f_latent_flowers128/*/plots/loss_curves.jpg": "phase3f_latent_flowers128_loss.jpg",
        "phase3f_latent_flowers128/*/plots/per_loop_loss.jpg": "phase3f_latent_flowers128_per_loop.jpg",
        "phase3g_latent_dit_flowers128/*/plots/samples/epoch_020.jpg": "phase3g_latent_dit_flowers128_samples.jpg",
        "phase3g_latent_dit_flowers128/*/plots/per_loop_loss.jpg": "phase3g_latent_dit_flowers128_per_loop.jpg",
        "phase4_audio_esc50/*/plots/samples/epoch_*.jpg": "phase4_esc50_samples.jpg",
        "phase4_audio_esc50/*/plots/flops_matched_benchmark.jpg": "phase4_esc50_flops_benchmark.jpg",
        "phase6_unified/*/plots/samples/epoch_*.jpg": "unified_aetherloop_smoke_samples.jpg",
        "phase6_unified_hq/*/plots/samples/epoch_*.jpg": "unified_aetherloop_hq_samples.jpg",
        "phase6_unified_hq/*/plots/loss_curves.jpg": "unified_hq_training_curves.jpg",
        "phase6_unified_hq/*/plots/metrics_overview.jpg": "unified_hq_metrics_overview.jpg",
        "phase6l_unified_latent/*/plots/samples/epoch_008.jpg": "phase6l_unified_latent_samples.jpg",
        "phase6l_unified_latent/*/plots/loss_curves.jpg": "phase6l_unified_latent_curves.jpg",
        "phase6l_unified_latent/*/plots/metrics_overview.jpg": "phase6l_unified_latent_overview.jpg",
        "phase6l_unified_latent_t5/*/plots/samples/epoch_016.jpg": "phase6l_t5_long_samples.jpg",
        "phase6l_unified_latent_t5/*/plots/loss_curves.jpg": "phase6l_t5_long_curves.jpg",
        "phase6l_unified_latent_t5/*/plots/per_loop_loss.jpg": "phase6l_t5_long_per_loop.jpg",
    }
    for pattern, dest_name in copy_map.items():
        src = _latest_file(pattern)
        if src is not None:
            dest = DOCS_FIG_DIR / dest_name
            shutil.copy2(src, dest)
            generated.append(dest)
        else:
            print(f"[skip] No match found for outputs/{pattern}")

    # Build clean Before (2.7M Smoke) vs After (15.3M HQ) quantitative comparison chart
    hq_cmp = DOCS_FIG_DIR / "before_vs_after_hq.jpg"
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
    fig.patch.set_facecolor("white")

    # Panel 1: CIFAR-10 Classification Accuracy (%)
    ax = axes[0]
    b1 = ax.bar(["2.7M Smoke\n(160 steps/task)", "15.3M HQ\n(640 steps/task)"], [32.03, 53.32],
                color=["#94a3b8", "#2563eb"], width=0.52, edgecolor="#1e293b", lw=0.8)
    ax.set_ylabel("Top-1 Val Accuracy (%)", fontweight="bold")
    ax.set_title("CIFAR-10 Classification ↑", fontweight="bold")
    ax.set_ylim(0, 68)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}%",
                ha="center", va="bottom", fontweight="bold", fontsize=9.5)

    # Panel 2: Audio Spectrogram Error (lower is better)
    ax = axes[1]
    x = [0, 1]
    w = 0.34
    s1 = ax.bar([i - w / 2 for i in x], [0.1511, 0.1004], width=w, color="#94a3b8", edgecolor="#1e293b", lw=0.7, label="2.7M Smoke")
    s2 = ax.bar([i + w / 2 for i in x], [0.0810, 0.0474], width=w, color="#7c3aed", edgecolor="#1e293b", lw=0.7, label="15.3M HQ")
    ax.set_xticks(x)
    ax.set_xticklabels(["Spectral Conv", "Mel L1"])
    ax.set_ylabel("Error (lower is better)", fontweight="bold")
    ax.set_title("Audio Mel Quality ↓ (Seam=1.001)", fontweight="bold")
    ax.set_ylim(0, 0.20)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.2)
    for b in list(s1) + list(s2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.004, f"{b.get_height():.3f}",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    # Panel 3: Text Bits-Per-Character (lower is better)
    ax = axes[2]
    b3 = ax.bar(["2.7M Smoke\n(Gibberish)", "15.3M HQ\n(Pseudo-Shakespeare)"], [3.7341, 2.3870],
                color=["#94a3b8", "#dc2626"], width=0.52, edgecolor="#1e293b", lw=0.8)
    ax.set_ylabel("Val BPC (lower is better)", fontweight="bold")
    ax.set_title("TinyShakespeare Text BPC ↓", fontweight="bold")
    ax.set_ylim(0, 4.5)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    for b in b3:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08, f"{b.get_height():.2f}",
                ha="center", va="bottom", fontweight="bold", fontsize=9.5)

    fig.suptitle("Phase 6 Quality Upgrade: 2.7M Smoke Run vs. 15.3M HQ Unified Run (Single Shared Core)",
                 fontsize=12.5, fontweight="bold", color="#0f172a")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(hq_cmp, format="jpeg", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    generated.append(hq_cmp)

    # Build Pixel (64px) vs. Latent SD-VAE (128px) Flowers-102 breakthrough comparison chart
    fl_cmp = DOCS_FIG_DIR / "pixel_vs_latent_flowers.jpg"
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
    fig.patch.set_facecolor("white")

    labels_fl = ["Pixel 64px\nNo-REPA\n(3.47M)", "Pixel 64px\n+DINOv2 REPA\n(3.47M)", "Latent 128px\nSD-VAE\n(12.45M)"]
    colors_fl = ["#94a3b8", "#f59e0b", "#16a34a"]

    ax = axes[0]
    bars = ax.bar(labels_fl, [1.3906, 1.3994, 0.6567], color=colors_fl, width=0.55, edgecolor="#1e293b", lw=0.8)
    ax.set_ylabel("DINOv2-FID (N=128, lower is better)", fontweight="bold")
    ax.set_title("Real Semantic DINOv2-FID ↓", fontweight="bold")
    ax.set_ylim(0, 1.75)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.04, f"{b.get_height():.3f}",
                ha="center", va="bottom", fontweight="bold", fontsize=9.5)

    ax = axes[1]
    bars = ax.bar(labels_fl, [5150.5, 5170.2, 3057.6], color=colors_fl, width=0.55, edgecolor="#1e293b", lw=0.8)
    ax.set_ylabel("Peak GPU VRAM (MB)", fontweight="bold")
    ax.set_title("Peak VRAM ↓ (4× More Pixels!)", fontweight="bold")
    ax.set_ylim(0, 6400)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 120, f"{b.get_height():,.0f}",
                ha="center", va="bottom", fontweight="bold", fontsize=9.0)

    ax = axes[2]
    bars = ax.bar(labels_fl, [18.5, 20.6, 163.4], color=colors_fl, width=0.55, edgecolor="#1e293b", lw=0.8)
    ax.set_ylabel("Throttled Throughput (samples/sec)", fontweight="bold")
    ax.set_title("Training Speed ↑ (Warm Laptop GPU)", fontweight="bold")
    ax.set_ylim(0, 205)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 4, f"{b.get_height():.1f}",
                ha="center", va="bottom", fontweight="bold", fontsize=9.5)

    fig.suptitle("Flowers-102 Breakthrough: Pixel Space (64×64 Blobs) vs. Frozen SD-VAE Latent Space (128×128 Flowers)",
                 fontsize=12.0, fontweight="bold", color="#0f172a")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(fl_cmp, format="jpeg", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    generated.append(fl_cmp)

    # Build Phase 3G S*T=32 Matched-FLOPs DINOv2-FID Proof Chart
    dit_flops_path = DOCS_FIG_DIR / "phase3g_latent_dit_flops_benchmark.jpg"
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))
    fig.patch.set_facecolor("white")

    cfg_lbls = ["S=32, T=1\n(32 passes)", "S=16, T=2\n(32 passes)", "S=8, T=4\n(32 passes)", "S=32, T=4\n(128 passes)"]
    fids = [1.0857, 1.0019, 0.9705, 0.9708]
    lats_s = [26.60, 25.15, 23.91, 100.81]
    cols = ["#94a3b8", "#3b82f6", "#16a34a", "#cbd5e1"]

    ax = axes[0]
    b1 = ax.bar(cfg_lbls, fids, color=cols, width=0.58, edgecolor="#1e293b", lw=0.8)
    ax.set_ylabel("DINOv2-FID (N=128, lower is better)", fontweight="bold")
    ax.set_title("Matched-FLOPs DINOv2-FID ↓ (S×T=32 vs. 128)", fontweight="bold")
    ax.set_ylim(0.85, 1.16)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008, f"{b.get_height():.4f}",
                ha="center", va="bottom", fontweight="bold", fontsize=8.8)

    ax = axes[1]
    b2 = ax.bar(cfg_lbls, lats_s, color=cols, width=0.58, edgecolor="#1e293b", lw=0.8)
    ax.set_ylabel("Wall-Clock Latency for 128 Images (s)", fontweight="bold")
    ax.set_title("Sampling Latency ↓ (4.2× Faster Than 32×4)", fontweight="bold")
    ax.set_ylim(0, 120)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    for b in b2:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.2, f"{b.get_height():.1f}s",
                ha="center", va="bottom", fontweight="bold", fontsize=8.8)

    fig.suptitle("Phase 3G Latent Looped-DiT (5.86M, 128px): Internal Loops Beat Pure ODE Steps at Matched FLOPs",
                 fontsize=11.6, fontweight="bold", color="#0f172a")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(dit_flops_path, format="jpeg", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    generated.append(dit_flops_path)

    # Build Phase 6L T=3 (8 ep) vs T=5 Long (16 ep) Unified Comparison Chart
    t35_path = DOCS_FIG_DIR / "phase6l_t3_vs_t5_comparison.jpg"
    fig, axes = plt.subplots(1, 4, figsize=(15.0, 4.0))
    fig.patch.set_facecolor("white")
    pair_lbls = ["T=3\n(8 ep)", "T=5 Long\n(16 ep)"]
    pair_cols = ["#64748b", "#2563eb"]

    panels = [
        ("Flowers-102 Cls Acc (%) ↑", [63.28, 69.92], 85.0, "{:.1f}%", "Top-1 Acc (%)"),
        ("Flowers-102 Gen Val Loss ↓", [0.9766, 0.9291], 1.15, "{:.3f}", "Latent FM MSE"),
        ("Real ESC-50 Mel L1 ↓", [0.0970, 0.0894], 0.125, "{:.4f}", "Log-Mel L1"),
        ("TinyShakespeare BPC ↓", [2.3859, 2.0418], 2.95, "{:.3f}", "Bits / Char"),
    ]
    for ax, (title, vals, ylim, fmt, ylabel) in zip(axes, panels):
        bars = ax.bar(pair_lbls, vals, color=pair_cols, width=0.52, edgecolor="#1e293b", lw=0.8)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.set_ylabel(ylabel, fontweight="bold", fontsize=8.5)
        ax.set_ylim(0, ylim)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + ylim * 0.025,
                    fmt.format(b.get_height()), ha="center", va="bottom", fontweight="bold", fontsize=9.0)

    fig.suptitle("Phase 6L Scaling (Same 15.42M Params, 95.3% Shared Core): T=3 (8 ep) vs. T=5 Long (16 ep) on 100% Real Data",
                 fontsize=11.6, fontweight="bold", color="#0f172a")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(t35_path, format="jpeg", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    generated.append(t35_path)

    print("\n=== Documentation Figures Saved ===")
    for p in generated:
        print(f"  - {p.relative_to(REPO_ROOT)} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
